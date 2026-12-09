# FactorJoin

- **Original Paper:** _FactorJoin: A New Cardinality Estimation Framework for
  Join Queries_
- **Authors:** Ziniu Wu, Parimarjan Negi, Mohammad Alizadeh, Tim Kraska, and
  Samuel Madden
- **Published:** SIGMOD 2023 (Proceedings of the ACM on Management of Data 1(1),
  Article 41)
- **Link:** <https://doi.org/10.1145/3588721>, technical report with appendices:
  <https://arxiv.org/abs/2212.05526>
- **Reference Implementation:** <https://github.com/wuziniu/FactorJoin>

FactorJoin estimates join queries using only single-table statistics. It models
a join query as a factor graph: one variable per join equivalence class, one
factor per table. The factor of a table is the distribution of its join keys under
the table's filters, which is provided by a pluggable single-table estimator.
Summing out all variables of the graph yields the cardinality of the query.

To keep the factors small, the values of each key group (keys that are connected
by PK/FK relationships) are split into _k_ bins by the Greedy Bin Selection
Algorithm (GBSA). For every key and bin, FactorJoin stores the count of the bin's
most frequent value (MFV). Variable elimination bounds the join size of every bin
by these MFV counts. The result is a _probabilistic_ upper bound: it is a true upper
bound as long as the single-table estimates do not under-estimate the true cardinalities
and no table joins over more than two keys in the query. Tables with more keys are
approximated by assuming independent keys (see below), which can under-estimate
the cardinality even if the single-table estimates are exact.

We implement FactorJoin from scratch based on the original paper, its technical
report and the reference implementation. Under the hood we use NumPy for the
binning and the variable elimination, and push all counting work into the
database.

## High-level Interface

FactorJoin implements the PostBOUND [`CardinalityEstimator`](https://postbound.readthedocs.io/en/latest/api/core/optimization-pipelines.html#postbound.CardinalityEstimator)
interface. The `FactorJoinEstimator` acts as the central entrypoint. FactorJoin
works in two phases:

- **Offline:** `build_factorjoin()` bins the join keys of all key groups of the
  schema (`bins_from_schema()`), computes the MFVs of the keys
  (`KeyStatistics.compute()`) and builds a single-table estimator for every table.
- **Online:** `FactorJoinEstimator.calculate_estimate()` builds the factor graph
  of an intermediate (`FactorGraph.from_query()`) and computes its bound by variable
  elimination (`FactorGraph.upper_bound()`). Base tables are estimated directly
  by their single-table estimator. The online phase does not access the database
  for statistics (only the sampling estimator accesses it to draw samples).

The single-table estimators implement the `SingleTableEstimator` protocol. Two
estimators are built in, following the paper's experiments:

- `BayesCard` (the paper's default for STATS-CEB) wraps a BayesCard network (see
  `postbound_extensions.bayescard`) that models the table's filter columns together
  with its join keys. The keys are discretized by their FactorJoin bins.
- `RandomSampler` (the paper's default for IMDB-JOB) evaluates the filters on a
  uniform random sample of the table.

Any other estimator can be plugged in through an `EstimatorFactory` (with
`base_estimators="custom"`).

The following functions and classes capture important concepts of the original
paper:

- `Binning` assigns the values of a key group to bins. Since GBSA groups values
  by their frequency, bins are arbitrary value sets rather than intervals.
- `gbsa()` implements the Greedy Bin Selection Algorithm, `greedy_bin_selection()`
  applies it to the keys of a key group.
- `calculate_mfvs()` computes the MFV counts of a key per bin, `KeyStatistics`
  holds the binning and the MFVs of all keys.
- `FactorGraph`, `JoinKeyVariable` and `Factor` model the factor graph.
  `eliminate_variable()` implements a single step of the variable elimination with
  the (generalized) MFV bound of the paper.

### Hyperparameters

All hyperparameters are collected in the `FactorJoinSpec`. Its defaults follow the
paper's experiments.

| Parameter         | Default       | Description                                                                                                                          |
| ----------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `bins_k`          | 100           | Number of bins per key group. The paper finds _k_ = 100 to work best end-to-end.                                                     |
| `base_estimators` | `"bayescard"` | Single-table estimator: `"bayescard"`, `"sampling"` or `"custom"`.                                                                   |
| `sample_frac`     | 0.01          | Sampling rate of `RandomSampler` (paper: 1%).                                                                                        |
| `min_sample_size` | 1000          | Minimum sample size of `RandomSampler`. Smaller tables are used completely.                                                          |
| `seed`            | 0             | Seed for GBSA. Does not affect the sampler (samples are drawn by the database) or BayesCard (configured by its own `BayesCardSpec`). |

The BayesCard networks are configured by a separate `BayesCardSpec`
(`bayescard_spec` parameter of `build_factorjoin()` and `load_or_build()`). If a
workload is given, each network models the columns that the workload filters on.
Otherwise, it models all columns of its table, which can be impractical for tables
with many or wide (e.g. long text) columns.
Please note further that the BayesCard backend requires a workload to be constructed.

### Supported Queries

FactorJoin supports inner equi-joins between join keys (including self joins and
cyclic queries) and conjunctive filters. Some restrictions apply:

- All join keys must belong to a key group of the schema, i.e. be part of a
  primary key/foreign key relationship. All keys of a join class must belong to
  the same key group.
- A join class must not contain two keys of the same table (e.g.
  `a.x = b.y AND a.z = b.y`).
- Unsupported joins are currently not rejected up front. Outer joins, disjunctive
  join predicates and joins between non-key columns raise a `ValueError` when an
  estimate is calculated. Non-equi joins (e.g. `a.x < b.y`) form no join class, so
  their tables are estimated as a cross product.
- Which filters are supported depends on the single-table estimator. `BayesCard`
  supports the predicates of `postbound_extensions.bayescard` and ignores all other
  predicates (e.g. _LIKE_, _OR_) with a warning. `RandomSampler` evaluates the
  filters in the database and therefore supports arbitrary predicates.

## Storing FactorJoin Models

The offline phase scans all join keys and builds the single-table estimators. This
takes a couple of seconds on Stats and about a minute for the binning and MFVs of
IMDB (using DuckDB). An estimator can be persisted using the `store()` method.
Afterwards, `FactorJoinEstimator.load()` re-creates the estimator.

The generally recommended pattern is to use `FactorJoinEstimator.load_or_build()`.
It checks, whether a catalog has been persisted at the given location. If it has,
it will be loaded. Otherwise, the estimator is built and stored.

A stored estimator consists of a catalog file (_factorjoin-catalog.json_) and a
data directory next to it (_factorjoin-catalog-data/_):

- The catalog contains the specs, the key groups and the MFVs of all keys.
- The binning of each key group is stored as a NumPy archive
  (_binnings/group-&lt;i&gt;.npz_) and linked from the catalog.
- The BayesCard network of each table is stored as a JSON file
  (_networks/&lt;table&gt;.json_) and linked from the catalog.

Catalogs whose file name ends in _.xz_ are compressed using LZMA (including the
network files). Samplers do not store any data, they are re-created from the spec.
Custom estimators cannot be stored, they are re-built by an `EstimatorFactory` that
has to be passed to `load()`. The links are stored as paths, so a catalog that was
stored with relative paths has to be loaded from the same working directory. Loading
a catalog requires access to the database, since the column data types are used
to restore the stored values.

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
# We use the same hyperparameters as the paper (k=100 bins, BayesCard as
# single-table estimator). For IMDB, the paper uses sampling instead:
# FactorJoinSpec(base_estimators="sampling")
factorjoin_spec = pbx.factorjoin.FactorJoinSpec.default()

# If no catalog exists, build the estimator and store it. Otherwise, reload the
# existing catalog. The workload determines the columns of the BayesCard networks.
factorjoin = pbx.factorjoin.FactorJoinEstimator.load_or_build(
    "models/factorjoin/stats", database=pg_instance, workload=stats, spec=factorjoin_spec
)


#
# Step 3: Evaluation
#
# We can already use this optimizer to estimate the cardinality of different queries:
query = stats["q-10"]
print(factorjoin.calculate_estimate(query, query.tables()))

# Or we can run the PostBOUND benchmarking utilities
pb.bench.execute_workload(
    stats,
    on=factorjoin,
    query_preparation={"analyze": True, "prewarm": True},
    name="factorjoin-test",
    progressive_output="factorjoin-benchmark.parquet",
    logger="tqdm",
)
```

## Deviations from the Original Paper

The FactorJoin implementation contains a faithful adaptation of the following
features:

- Key groups derived from the primary key/foreign key relationships of the schema,
  with _k_ bins per group computed by GBSA
- 1-D MFV counts for every join key and bin
- The factor graph of a query with one variable per join class and one factor per
  table, where tables with two join keys have a 2-D factor (the joint distribution
  of both keys)
- Variable elimination with the probabilistic upper bound of the paper (eq. 5,
  generalized to an arbitrary number of keys per bin)
- BayesCard and uniform sampling (1%) as single-table estimators

The paper leaves several details open. Wherever this is the case, we follow the
reference implementation, unless it contradicts the paper or contains obvious
errors. In particular:

- **Join classes.** The variables of the factor graph are the join classes of the
  query, not the key groups of the schema as in the reference. For example,
  `ml.movie_id = t1.id AND ml.linked_movie_id = t2.id` yields two variables. This
  is required for self joins, which the paper explicitly supports.
- **Bin budget.** Every key group receives _k_ = 100 bins, as in the paper's
  experiments. The reference uses 200 bins for Stats and hard-coded bins (derived
  from a workload) for IMDB. The workload-based distribution of the bin budget
  (Sec. 4.2) is not implemented.
- **GBSA.** Keys are ordered by their number of distinct values, as the paper
  defines the domain size (the reference uses the number of rows). Gaps of the
  pseudocode are filled from the reference: unique keys (e.g. primary keys) do not
  influence the binning and values that only occur in them get an extra bin (i.e.
  at most _k_ + 1 bins; as in the reference's non-greedy binning paths, its GBSA
  path puts these values into bin 0), values that are new to a key are assigned
  to the bin with the closest mean frequency (of the current key, the reference
  uses the first key's), bins are split at the minimum-variance threshold, and
  the last key uses the entire remaining budget. Two bugs of the reference's
  binning are not reproduced. See `gbsa()` for details.
- **NULL keys** do not belong to any bin, since they never satisfy an equi-join.
- **MFVs of 2-D factors.** Tables that join over two keys carry the 1-D MFVs of
  both keys, as described in the paper. The reference uses 2-D MFVs per bin cell
  instead. MFVs are capped at the count of their bin (as in the reference), since
  a value can never occur more often than its bin contains rows.
- **More than two keys.** Tables that join over more than two keys in a query are
  split into 1-D factors, assuming independence between the keys (as in the
  reference's sampling path). Neither paper nor reference describe higher
  dimensional factors. If the keys are correlated, the result is no longer an upper
  bound, even with exact single-table estimates.
- **MFVs of joined tables.** During variable elimination, the paper multiplies "the
  corresponding" MFV counts of the joined tables. Once a variable is summed out,
  the corresponding bin is undefined. We multiply the MFVs of the remaining keys
  with the largest MFV of the eliminated key in each other factor, which keeps
  the bound sound. The reference instead keeps the base MFVs of the remaining keys,
  which can underestimate the cardinality even if the single-table estimates are
  exact.
- **Elimination order.** The paper does not specify an elimination order, we use
  the reference's heuristic, including a quirk of its tie-breaking (see
  `FactorGraph.elimination_order()`).
- **Sampling.** `RandomSampler` draws a fresh sample for every estimate with
  filters (cached per query for identical requests) instead of materializing one
  sample table per table, since we do not modify the database. Tables without
  filters are not sampled, their exact key distribution is used (as in the
  reference). Different from the reference, `min_sample_size` also applies to
  larger tables whose sample would be smaller.
- **Empty samples.** The paper does not specify how filters that match no sampled
  row are estimated. An estimate of 0 would turn the bound of every intermediate
  that contains the table into 0, so we follow the reference: the filtered table
  is assumed to contain a single sampled row, distributed like the unfiltered
  table. Scaled up, this is |T| / sample size rows, e.g. 100 rows for large tables
  at a 1% sampling rate (the reference always assumes 100 rows, capped at the table
  size). Different from the reference, tables that are sampled completely (at
  most `min_sample_size` rows) are estimated as 0 in this case, since then no row
  satisfies the filters.
- **BayesCard columns.** The paper does not specify which columns the BayesCard
  networks model. If a workload is given, they model the columns that the workload
  filters on, otherwise all columns of the table (the reference models all columns
  except for hand-picked ones). Key distributions are always computed by exact
  inference (as in the reference).

Finally, we currently do not implement the progressive estimation of all
sub-plans that reuses the factors of smaller intermediates (Sec. 5.2), i.e. every
intermediate is estimated by a full variable elimination. We also do not implement
incremental model updates (Sec. 4.3) or the alternative binning strategies of the
paper's ablation study.

## Authors and License

This implementation of FactorJoin has been contributed by Rico Bergmann. It is
provided as part of the [Optimizer Collection project](https://github.com/Optimizer-Playground/Optimization-Techniques)
and licensed under the same conditions.

## References

Ziniu Wu, Parimarjan Negi, Mohammad Alizadeh, Tim Kraska, and Samuel Madden:
_FactorJoin: A New Cardinality Estimation Framework for Join Queries_ (SIGMOD 2023);
[doi:10.1145/3588721](https://doi.org/10.1145/3588721)

Technical report: [arXiv:2212.05526](https://arxiv.org/abs/2212.05526)

Reference implementation: <https://github.com/wuziniu/FactorJoin>
