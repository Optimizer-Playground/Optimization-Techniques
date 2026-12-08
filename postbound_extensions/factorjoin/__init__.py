"""FactorJoin - Join cardinality estimation by combining single-table estimates.

FactorJoin estimates join queries using only single-table statistics. It models a join query as a factor graph: one
variable per join class (a set of keys that are equal), one factor per table. The factor of a table is the
distribution of its join keys under the table's filters, provided by a pluggable single-table estimator. Summing out
the variables of the graph yields the cardinality of the query.

To keep the factors small, the values of each key group (keys that are connected by PK/FK relationships) are split
into k bins by the Greedy Bin Selection Algorithm (GBSA). For every key and bin, FactorJoin stores the count of the
bin's most frequent value (MFV). Variable elimination then bounds the join size of every bin by the MFV counts,
which yields a probabilistic upper bound: it is an upper bound if the single-table estimates are exact.


High-level API
--------------

FactorJoin implements the PostBOUND
`CardinalityEstimator <https://postbound.readthedocs.io/en/latest/api/core/optimization-pipelines.html#postbound.CardinalityEstimator>`__
interface. The `FactorJoinEstimator` acts as the central entrypoint. FactorJoin has two phases:

- The offline phase (`build_factorjoin`) bins the join keys (`bins_from_schema`), computes their MFVs
  (`KeyStatistics.compute`) and builds a single-table estimator for every table. All hyperparameters are part of the
  `FactorJoinSpec`.
- The online phase (`FactorJoinEstimator.calculate_estimate`) builds the factor graph of each intermediate
  (`FactorGraph.from_query`) and computes its bound by variable elimination (`FactorGraph.upper_bound`). It does not
  access the database for statistics (only the samplers access it to draw samples).

In addition to the estimator, the following components capture important concepts of the original paper:

- `Binning` assigns the values of a key group to bins. `gbsa` implements the binning algorithm, `greedy_bin_selection`
  applies it to the keys of a group.
- `calculate_mfvs` computes the MFV counts of the keys, `KeyStatistics` holds binning and MFVs of all keys.
- `SingleTableEstimator` is the protocol of the single-table estimators. `BayesCard` (the paper's default for
  STATS-CEB) and `RandomSampler` (the paper's default for IMDB-JOB) are the built-in estimators, others can be
  plugged in by an `EstimatorFactory`.
- `FactorGraph`, `JoinKeyVariable` and `Factor` model the factor graph, `eliminate_variable` implements a single step
  of the variable elimination with the generalized MFV bound.


Storing FactorJoin Catalogs
---------------------------

Since the offline phase scans all join keys (and builds BayesCard networks), it should not be repeated for every run.
`FactorJoinEstimator.store` persists the estimator: a catalog file contains the spec, the key groups and the MFVs,
while binnings and BayesCard networks are stored next to it and linked from the catalog. `FactorJoinEstimator.load`
re-creates the estimator. The recommended pattern is `FactorJoinEstimator.load_or_build`, which loads an existing
catalog or builds and stores a new one.


Example
-------

.. code:: python

    import postbound as pb
    import postbound_extensions as pbx

    pg_instance = pb.postgres.connect(config_file=".pg-connect-stats.toml")
    stats = pb.workloads.stats()

    # Build the estimator with the paper's defaults (k=100 bins, BayesCard), or load it if it already exists.
    # The workload determines the columns that the BayesCard networks model.
    factorjoin = pbx.factorjoin.FactorJoinEstimator.load_or_build(
        "models/factorjoin/stats", database=pg_instance, workload=stats
    )

    query = stats["q-10"]
    print(factorjoin.calculate_estimate(query, query.tables()))

    # Or use it in an optimization pipeline
    pipeline = pb.MultiStageOptimizationPipeline(pg_instance).use(factorjoin).build()


Deviations from the Original Paper
----------------------------------

Where the paper is silent, gaps are filled from the reference implementation. Notable decisions:

- The variables of the factor graph are the join classes of the query, not the key groups of the schema. This
  supports self joins, which the paper explicitly allows.
- GBSA orders keys by their number of distinct values (as the paper defines the domain size). Details of the binning
  that the paper leaves open (unique keys, values that a key does not contain, the split rule) are documented in
  `gbsa`.
- Factors of tables that join over two keys carry the 1-D MFVs of both keys (as in the paper), not the reference's
  2-D MFVs per bin cell. Tables that join over more than two keys are modelled assuming independence between the keys.
- The MFV of a joined intermediate (message) multiplies the MFVs of the remaining keys with the largest MFV of the
  eliminated key, which keeps the bound sound. The paper multiplies "the corresponding" MFVs, which is undefined once
  the bin is summed out (see `eliminate_variable`).
- The elimination order follows the reference's heuristic (see `FactorGraph.elimination_order`).
- Every intermediate is estimated by a full variable elimination. The progressive reuse of joined factors (Sec. 5.2)
  is not implemented yet. Incremental updates (Sec. 4.3) are not supported.


References
----------

.. [Wu2023] Ziniu Wu et al.: "FactorJoin: A New Cardinality Estimation Framework for Join Queries"
   SIGMOD 2023, https://doi.org/10.1145/3588721
.. Reference Implementation: https://github.com/wuziniu/FactorJoin
"""

from ._base import EstimatorFactory, SingleTableEstimator
from ._bayescard import BayesCard, BinningDiscretizer
from ._binning import (
    Binning,
    KeyBinning,
    KeyStatistics,
    bins_from_schema,
    calculate_bin_counts,
    calculate_mfvs,
    determine_key_bins,
    gbsa,
    greedy_bin_selection,
)
from ._core import BaseEstimatorKind, FactorJoinSpec
from ._estimator import FactorJoinEstimator, build_factorjoin
from ._factorgraph import Factor, FactorGraph, JoinKeyVariable, eliminate_variable
from ._sampling import RandomSampler

__all__ = [
    "BaseEstimatorKind",
    "BayesCard",
    "Binning",
    "BinningDiscretizer",
    "EstimatorFactory",
    "Factor",
    "FactorGraph",
    "FactorJoinEstimator",
    "FactorJoinSpec",
    "JoinKeyVariable",
    "KeyBinning",
    "KeyStatistics",
    "RandomSampler",
    "SingleTableEstimator",
    "bins_from_schema",
    "build_factorjoin",
    "calculate_bin_counts",
    "calculate_mfvs",
    "determine_key_bins",
    "eliminate_variable",
    "gbsa",
    "greedy_bin_selection",
]
