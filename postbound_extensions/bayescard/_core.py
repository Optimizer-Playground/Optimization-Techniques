from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal

import postbound as pb

if TYPE_CHECKING:
    from ._discretize import ColumnDiscretizer
    from ._weights import ColumnWeights

InferenceMethod = Literal["exact", "progressive_sampling"]


@dataclass(frozen=True)
class BayesCardSpec:
    """All configuration parameters of BayesCard. The defaults follow the reference implementation.

    Training
    --------
    n_training_samples : int
        Number of rows sampled for structure learning (reference: ``--sample_size 200000``). CPTs are always fitted
        on the full table.

    Discretization
    --------------
    mcv_size : int
        Number of most common values that receive their own code in categorical columns (reference: ``n_mcv=30``).
    categorical_bins : int
        Number of equal-frequency bins for the remaining values of categorical columns (reference: ``n_bins=60``).
    quantile_bins : int
        Number of quantile bins for continuous columns (reference: ``pd.qcut(..., 120)``).
    categorical_threshold : int
        Numeric columns (integer, floating-point, decimal, date/time) with more distinct values are treated as
        continuous (reference: 10,000). Deliberate deviation: the reference effectively applies this rule to
        floating-point columns only.

    Predicates
    ----------
    continuous_equality_width : float
        Equality predicates on continuous columns are treated as the range [v - w, v + w] (reference:
        ``query_decoding(epsilon=0.5)``).
    continuous_strict_epsilon : float
        Strict bounds on continuous columns are shifted by this amount (reference:
        ``construct_table_query(epsilon=1e-6)``).

    Inference
    ---------
    inference : InferenceMethod
        ``"exact"`` uses variable elimination (reference default: ``--infer_algo exact``), ``"progressive_sampling"``
        uses the sampling-based inference of the paper's Algorithm 1.
    n_inference_samples : int
        Number of samples for progressive sampling (reference: ``sample_size=1000`` for single-table queries).
    hard_sample : bool
        Sampling mode for progressive sampling, see `progressive_sampling`. *True* (default) keeps one path per sample
        and is unbiased. *False* is the paper's Algorithm 1, which is biased when constrained nodes lie on different
        branches of the tree (e.g. constrained siblings); we reproduce that bias on purpose. The reference defaults to
        a third, differently biased mode, which is not reproduced.
    seed : int | None
        Seed for progressive sampling. Unseeded by default, like the reference. Training samples are drawn by the
        database and are not affected.
    """

    n_training_samples: int = 200_000

    mcv_size: int = 30
    categorical_bins: int = 60
    quantile_bins: int = 120
    categorical_threshold: int = 10_000

    continuous_equality_width: float = 0.5
    continuous_strict_epsilon: float = 1e-6

    inference: InferenceMethod = "exact"
    n_inference_samples: int = 1000
    hard_sample: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.inference not in ("exact", "progressive_sampling"):
            raise ValueError(f"Unknown inference method: {self.inference}")
        positive = ("n_training_samples", "categorical_bins", "quantile_bins", "n_inference_samples")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        nonnegative = ("mcv_size", "categorical_threshold", "continuous_equality_width", "continuous_strict_epsilon")
        for name in nonnegative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")

    @staticmethod
    def default() -> BayesCardSpec:
        return BayesCardSpec()

    def describe(self) -> pb.util.jsondict:
        return asdict(self)


@dataclass(frozen=True)
class NetworkSpec:
    """Describes which columns of a single table the Bayes network models (but not how they are correlated).

    Parameters
    ----------
    table : pb.TableReference
        The (non-aliased) table that the network models.
    columns : Sequence[pb.ColumnReference]
        The filter columns, i.e. columns that the workload places predicates on. These are discretized with the
        default BayesCard strategy unless a pre-built discretizer is supplied in `discretizers`.
    key_columns : Sequence[pb.ColumnReference], optional
        Join keys whose (bucketized) distribution the network must be able to output. This is only needed for the
        FactorJoin integration. Key columns are always part of the network, even if the workload never filters on
        them, and they must be discretized by a pre-built scheme. A column may be both a filter and a key column, in
        which case it becomes a single node.
    discretizers : Mapping[pb.ColumnReference, ColumnDiscretizer], optional
        Pre-built discretization schemes (e.g. FactorJoin's join-key buckets). These take precedence over the default
        strategy.
    weights : Mapping[pb.ColumnReference, ColumnWeights], optional
        Evidence weights for columns with a pre-built discretizer. Columns with a pre-built discretizer but without
        weights receive `FrequencyWeights` computed from the column's exact value frequencies.
    """

    table: pb.TableReference
    columns: Sequence[pb.ColumnReference]
    key_columns: Sequence[pb.ColumnReference] = ()
    discretizers: Mapping[pb.ColumnReference, ColumnDiscretizer] = field(default_factory=dict)
    weights: Mapping[pb.ColumnReference, ColumnWeights] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for column in [*self.columns, *self.key_columns, *self.discretizers, *self.weights]:
            if column.table != self.table:
                raise ValueError(f"Column {column} does not belong to table {self.table}")
        missing_schemes = [column for column in self.key_columns if column not in self.discretizers]
        if missing_schemes:
            raise ValueError(f"Key columns require a pre-built discretizer: {missing_schemes}")
        orphaned_weights = [column for column in self.weights if column not in self.discretizers]
        if orphaned_weights:
            raise ValueError(f"Weights require a pre-built discretizer for the same column: {orphaned_weights}")

    @property
    def all_columns(self) -> Sequence[pb.ColumnReference]:
        """All columns that become network nodes (filter columns first, then key columns, without duplicates)."""
        return list(dict.fromkeys([*self.columns, *self.key_columns]))


BayesCardSchema = Mapping[pb.TableReference, NetworkSpec]


def infer_schema(workload: pb.Workload) -> BayesCardSchema:
    """Derives the networks to build from a workload.

    Each table of the workload receives a network over all columns that the workload filters on with predicates that
    BayesCard supports (see `Predicate2EvidenceWalker`). Columns that only occur in unsupported filters (e.g. ``LIKE``)
    are skipped, because they would never receive evidence. Tables without any (supported) filters still receive an
    (empty) network that provides their total cardinality. This deviates from the reference, which models all non-key
    columns of each table (minus some hand-picked irrelevant ones).
    """
    from ._bn import supported_filter_columns  # _bn depends on this module

    filter_columns: dict[pb.TableReference, dict[pb.ColumnReference, None]] = {}
    for query in workload.queries():
        for table in query.tables():
            columns = filter_columns.setdefault(table.drop_alias(), {})
            filters = query.filters_for(table)
            if filters is None:
                continue
            columns.update(dict.fromkeys(supported_filter_columns(filters)))

    return {
        table: NetworkSpec(table, columns=sorted(columns, key=lambda col: col.name))
        for table, columns in sorted(filter_columns.items(), key=lambda entry: entry[0].full_name)
    }
