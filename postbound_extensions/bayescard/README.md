# BayesCard

- **Original Paper:** _BayesCard: Revitalizing Bayesian Networks for Cardinality
  Estimation_
- **Authors:** Ziniu Wu, Amir Shaikhha, Rong Zhu, Kai Zeng, Yuxing Han, and
  Jingren Zhou
- **Published:** arXiv preprint, 2021
- **Link:** <https://arxiv.org/abs/2012.14743>
- **Reference Implementation:** <https://github.com/wuziniu/BayesCard>

BayesCard is a learned cardinality estimator that models the data distribution
of each table with a Bayesian network (BN). The network captures the correlations
between columns through a learned structure (e.g. a Chow-Liu tree) and conditional
probability tables (CPTs).

We implement the single-table part of BayesCard from scratch based on the original
paper and the reference implementation. Under the hood we use NumPy for inference
and push all counting work (CPTs, value frequencies) into the database.

## High-level Interface

BayesCard implements the PostBOUND [`CardinalityEstimator`](https://postbound.readthedocs.io/en/latest/api/core/optimization-pipelines.html#postbound.CardinalityEstimator)
interface. The `BayesCardEstimator` acts as the central entrypoint. It manages one
`BayesNetwork` per base table and estimates the cardinality of filtered base
tables. Estimates for joins are reported as unknown (see
[Deviations](#deviations-from-the-original-paper) below).

All hyperparameters (sample size for structure learning, discretization, inference
method, etc.) are collected in the `BayesCardSpec`. Its defaults follow the reference
implementation. Which columns are modelled is described by a `BayesCardSchema`,
i.e. a `NetworkSpec` per table. The schema can be provided explicitly, or derived
from a workload using `infer_schema()`, in which case each network models exactly
the columns that the workload filters on (with predicates that BayesCard supports).

The estimator can be created in different ways:

- `BayesCardEstimator.from_schema()` builds the networks for an explicit schema
- `BayesCardEstimator.infer_from()` infers the schema from a workload and builds
  the networks
- `BayesCardEstimator.load()` re-creates a previously stored estimator
- `BayesCardEstimator.load_or_build()` combines all of the above (see below)

In addition, the following functions and classes capture important concepts of
the original paper:

- `BayesNetwork` and `BayesNode` model the network itself, including exact
  inference by variable elimination over the ancestors of the constrained nodes
  (the paper's graph reduction).
- `build_network()` learns the Chow-Liu tree and fits the CPTs for a single table.
- `progressive_sampling()` implements the sampling-based inference algorithm.
- `ColumnConstraint`, `FrequencyWeights` and `CoverageWeights` translate filter
  predicates into evidence for the discretized columns.

## Storing BayesCard Models

Building the networks requires a sample of each table for structure learning and
a number of _GROUP BY_ queries to fit the CPTs. This is fast for most datasets
(a few seconds on Stats and JOB-light), but can take a couple of minutes for
workloads with large text columns (e.g. JOB). Therefore, an estimator can be
persisted as a JSON file using the `store()` method. Afterwards,
`BayesCardEstimator.load()` re-creates the estimator. Catalogs whose file name
ends in _.xz_ are compressed using LZMA.

The generally recommended pattern is to use `BayesCardEstimator.load_or_build()`.
It checks, whether a catalog has been persisted at the given location. If it has,
it will be loaded. Otherwise, the networks are built and stored.

Loading a catalog requires access to the database, since the column data types
are used to restore the stored values.

## Example

```py
#
# Step 1: generic setup
#
# As usual for PostBOUND, connect to our target database and load the workload
import postbound as pb
import postbound_extensions as pbx

pg_instance = pb.postgres.connect(config_file=".pg-connect-stats.toml")
stats = pb.workloads.stats()


#
# Step 2: build the estimator
#
# We use the same hyperparameters (sample size, number of bins, etc.)
# as the reference implementation
bayescard_spec = pbx.bayescard.BayesCardSpec.default()

# If no catalog exists, build networks for all columns that the workload filters on
# and store them. Otherwise, reload the existing catalog
bayescard = pbx.bayescard.BayesCardEstimator.load_or_build(
    "models/bayescard/stats", database=pg_instance, workload=stats, spec=bayescard_spec
)


#
# Step 3: Evaluation
#
# BayesCard estimates the cardinality of filtered base tables
query = stats["q-10"]
for table in query.tables():
    print(table, bayescard.calculate_estimate(query, table))

# Or all base table estimates at once
print(bayescard.estimate_cardinalities(query))
```

## Deviations from the Original Paper

The BayesCard implementation contains a faithful adaptation of the following features:

- One Bayesian network per table, with a Chow-Liu tree as structure (learned on
  a sample of 200,000 rows) and maximum-likelihood CPTs fitted on the full table
- Discretization of the columns as in the reference implementation: categorical
  columns keep their most common values and group the remaining values into
  equal-frequency bins, continuous columns are split into quantile bins
- Exact inference using variable elimination, restricted to the ancestors of the
  constrained columns (graph reduction)
- Progressive sampling (Algorithm 1 of the paper)

The paper describes BayesCard in terms of probabilistic programming languages and
leaves many details open. Wherever this is the case, we follow the reference
implementation. Beyond that, we deliberately deviate in the following aspects:

- **Single tables only.** We do not implement the multi-table estimation of the
  paper (ensembles of networks over joined tables, Algorithm 2). The authors published
  a follow-up paper (FactorJoin) that explicitly targets estimation of join queries
  with bayesian networks. Therefore, there is no real point in implementing the
  multi-table part of BayesCard. Our `NetworkSpec` already provides the necessary
  hooks (join-key columns with pre-built discretizations) to integrate with FactorJoin.
  BayesCard reports an unknown cardinality for all joins.
- **NULL values** receive their own code in every column, which also enables
  _IS NULL_ and _IS NOT NULL_ predicates. The reference instead drops all rows
  that contain a NULL value, but still scales the probabilities by the original
  table size.
- **Column types.** Integer, floating-point, decimal, and date/time columns are
  numeric and become continuous if they have many distinct values (both thresholds
  of the reference apply). All other columns, especially text columns, are always
  categorical. The reference effectively applies one of its thresholds to
  floating-point columns only and does not handle text columns with many distinct
  values.
- **Predicates.** In addition to the predicates of the reference (equality, ranges,
  and _IN_ on categorical columns), we support _BETWEEN_, _IS [NOT] NULL_, _<>_,
  _NOT IN_, as well as _IN_ on continuous columns. _LIKE_, _OR_, and _NOT_
  predicates are not supported (like in the paper). They are ignored with a warning,
  i.e. treated as if they would not filter anything.
- **Filter values** are always cast to the data type of their column. We do not
  emulate the type promotion rules of SQL. For example, a filter on a _DATE_
  column with a _TIMESTAMP_ value is treated as a filter on the date part of that
  value.
- **Progressive sampling** uses one path per sample by default (`hard_sample=True`,
  i.e. sequential importance sampling as in Naru), which is unbiased. Setting
  `hard_sample=False` gives Algorithm 1 exactly as described in the paper. Note
  that Algorithm 1 is biased if constrained columns lie on different branches of
  the tree (e.g. two constrained columns with the same parent), because it treats
  their predicates as independent. We reproduce this behavior on purpose. The
  default sampling mode of the reference implementation is a third variant (with
  a different bias), which we do not reproduce. Exact inference, which is the
  default inference method (and the method that the reference uses for the results
  of the paper), is not affected.
- **Modelled columns.** When inferred from a workload, the networks model only the
  columns that the workload filters on, instead of all non-key columns of each
  table.
- We do not port the hard-coded corrections for specific JOB-light filter values
  that the reference applies to its IMDB models.

Finally, we do not implement the JIT compilation of the inference procedure, model
updates, or structure learning algorithms other than Chow-Liu trees.

A detailed comparison of our implementation with the paper and the reference
implementation can be found in the audit report `bayescard-audit.md`.

## Authors and License

This implementation of BayesCard has been contributed by Rico Bergmann. It is
provided as part of the [Optimizer Collection project](https://github.com/Optimizer-Playground/Optimization-Techniques)
and licensed under the same conditions.

## References

Ziniu Wu et al.: _BayesCard: Revitalizing Bayesian Networks for Cardinality
Estimation_ (arXiv 2021); [arXiv:2012.14743](https://arxiv.org/abs/2012.14743)

Reference implementation: <https://github.com/wuziniu/BayesCard>
