"""BayesCard as single-table estimator of FactorJoin (the paper's default for STATS-CEB, Sec. 6.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, override

import numpy as np
import postbound as pb

from ..bayescard import BayesNetwork, NetworkSpec, build_network, infer_schema, progressive_sampling
from ..bayescard._bn import Predicate2EvidenceWalker
from ..bayescard._core import BayesCardSpec  # imported from _core, where ruff knows default() as immutable
from ..bayescard._discretize import ValueParser, register_discretizer_loader
from ._base import EstimatorFactory
from ._binning import Binning


class BinningDiscretizer:
    """Exposes a FactorJoin `Binning` as a BayesCard ``ColumnDiscretizer`` for a join key.

    The codes ``0, ..., n_bins - 1`` are the bins. The additional code ``n_bins`` is the NULL code. It also receives
    values outside of the binning's domain, which cannot occur in the training data (the binning covers every value
    of the key), only in filter literals.

    The JSON representation is the binning's own (`Binning.__json__`), i.e. a link to its ``.npz`` archive. Therefore,
    the binning has to be stored before the network is serialized.
    """

    def __init__(self, binning: Binning) -> None:
        self._binning = binning

    @property
    def binning(self) -> Binning:
        return self._binning

    @property
    def shape(self) -> tuple[int, ...]:
        return (self._binning.n_bins + 1,)

    @property
    def null_code(self) -> int:
        return self._binning.n_bins

    def discretize(self, value: Any) -> int:
        bin_idx = self._binning.bin_of(value)
        return self.null_code if bin_idx == Binning.NO_BIN else bin_idx

    def discretize_batch(self, values: Sequence[Any]) -> np.ndarray:
        codes = self._binning.bins_of(values).astype(np.int64)
        codes[codes == Binning.NO_BIN] = self.null_code
        return codes

    def __json__(self) -> pb.util.jsondict:
        return self._binning.__json__()

    @staticmethod
    def _load_json(json_data: dict, parser: ValueParser) -> BinningDiscretizer:
        return BinningDiscretizer(Binning.from_json(json_data))


register_discretizer_loader(Binning.JSON_TYPE, BinningDiscretizer._load_json)


class BayesCard:
    """Single-table estimator of FactorJoin based on a BayesCard network (`SingleTableEstimator`).

    The network models the filter columns of the table together with its join keys. The keys are discretized by their
    FactorJoin binning (see `BinningDiscretizer`), so the network directly outputs the binned key distribution of the
    filtered table (the factor of Lemma 1).

    Key distributions are always computed by exact inference (variable elimination), because progressive sampling only
    yields a single cardinality. The reference does the same (``Bayescard_BN.query_id_prob`` requires ``exact-jit``).
    The total cardinality follows `BayesCardSpec.inference`, just like `BayesCardEstimator`.

    Filters are translated by BayesCard's `Predicate2EvidenceWalker`: unsupported predicates (e.g. ``LIKE``, ``OR``,
    filters on columns that are not modelled) are ignored with a warning.

    Parameters
    ----------
    network : BayesNetwork
        The network of the table. Its key columns must be discretized by `BinningDiscretizer`.
    spec : BayesCardSpec | None, optional
        Configures the inference of the total cardinality. Should be the spec that was used to build the network.
    """

    @staticmethod
    def build(
        table: pb.TableReference,
        *,
        binning: Mapping[pb.ColumnReference, Binning],
        filter_columns: Sequence[pb.ColumnReference] | None = None,
        database: pb.Database,
        spec: BayesCardSpec = BayesCardSpec.default(),
        verbose: bool | pb.util.Logger = False,
    ) -> BayesCard:
        """Builds the network for `table`.

        Parameters
        ----------
        table : pb.TableReference
            The (non-aliased) table to model.
        binning : Mapping[pb.ColumnReference, Binning]
            The binning of the join keys. All keys of `table` that have a binning become key columns of the network.
            Keys of other tables are ignored.
        filter_columns : Sequence[pb.ColumnReference] | None, optional
            The columns that queries filter on, typically derived from a workload (see `factory`). The paper does not
            say which columns BayesCard models. If omitted, the network models all columns of the table. This is close
            to the reference, which models all columns except for hand-picked "irrelevant" ones (``Schemas/stats``),
            but may be impractical for tables with many or wide columns (e.g. long text columns): an inherent
            limitation of the approach. An empty sequence models only the keys.
        database : pb.Database
            The database that contains the table.
        spec : BayesCardSpec, optional
            The BayesCard hyperparameters.
        verbose : bool | pb.util.Logger, optional
            Whether to log the construction progress.
        """
        table = table.drop_alias()
        if filter_columns is None:
            filter_columns = list(database.schema().columns(table))
        key_columns = sorted((key for key in binning if key.table == table), key=str)
        network_spec = NetworkSpec(
            table=table,
            columns=[column.drop_table_alias() for column in filter_columns],
            key_columns=key_columns,
            discretizers={key: BinningDiscretizer(binning[key]) for key in key_columns},
        )
        network = build_network(table, spec=spec, schema={table: network_spec}, database=database, verbose=verbose)
        return BayesCard(network, spec=spec)

    @staticmethod
    def factory(
        workload: pb.Workload | None = None,
        *,
        spec: BayesCardSpec = BayesCardSpec.default(),
        verbose: bool | pb.util.Logger = False,
    ) -> EstimatorFactory:
        """Creates an `EstimatorFactory` that builds a BayesCard network for each table (see `build`).

        This follows the convention of `BayesCardEstimator`: if a `workload` is given, each network models the columns
        that the workload filters on (see `bayescard.infer_schema`). Tables that do not occur in the workload only model
        their keys. Without a workload, each network models all columns of its table.
        """
        filter_columns: dict[pb.TableReference, Sequence[pb.ColumnReference]] | None = None
        if workload is not None:
            filter_columns = {table: network_spec.columns for table, network_spec in infer_schema(workload).items()}

        def make_estimator(
            table: pb.TableReference, binning: Mapping[pb.ColumnReference, Binning], database: pb.Database
        ) -> BayesCard:
            columns = None if filter_columns is None else filter_columns.get(table.drop_alias(), ())
            return BayesCard.build(
                table, binning=binning, filter_columns=columns, database=database, spec=spec, verbose=verbose
            )

        return make_estimator

    def __init__(self, network: BayesNetwork, *, spec: BayesCardSpec | None = None) -> None:
        self._network = network
        self._spec = spec or BayesCardSpec.default()
        self._rng = np.random.default_rng(self._spec.seed)

        self._n_bins: dict[pb.ColumnReference, int] = {}
        for key in network.key_columns:
            discretizer = network.discretizer(key)
            if not isinstance(discretizer, BinningDiscretizer):
                raise TypeError(f"Key column {key} must be discretized by its FactorJoin binning")
            self._n_bins[key] = discretizer.binning.n_bins

    @property
    def network(self) -> BayesNetwork:
        return self._network

    @property
    def spec(self) -> BayesCardSpec:
        return self._spec

    def key_distribution(
        self, filters: pb.qal.AbstractPredicate | None, *, keys: Sequence[pb.ColumnReference]
    ) -> np.ndarray:
        """Estimates the number of rows of the filtered table per bin (resp. 2-D cell) of the given keys.

        Rows with a NULL key are not part of any bin. Hence, the distribution sums to the estimated number of filtered
        rows whose keys are all non-NULL.
        """
        if not keys:
            raise ValueError("At least one key must be provided")
        keys = [key.drop_table_alias() for key in keys]
        unknown_keys = [key for key in keys if key not in self._n_bins]
        if unknown_keys:
            raise ValueError(f"Keys are not modelled by the network for {self._network.table}: {unknown_keys}")

        evidence = Predicate2EvidenceWalker(self._network).translate(filters)
        distribution = self._network.predict_distribution(evidence, over=keys)
        # drop the NULL code, which is the last code of each key
        return distribution[tuple(slice(0, self._n_bins[key]) for key in keys)]

    def total_cardinality(self, filters: pb.qal.AbstractPredicate | None) -> pb.Cardinality:
        """Estimates the number of rows of the filtered table (including rows with NULL keys)."""
        if filters is None:
            return self._network.total_cardinality()

        evidence = Predicate2EvidenceWalker(self._network).translate(filters)
        if self._spec.inference == "exact":
            return self._network.estimate_cardinality(evidence)
        return pb.Cardinality.of(progressive_sampling(self._network, evidence, spec=self._spec, rng=self._rng))

    @override
    def __repr__(self) -> str:
        return f"BayesCard({self._network!r})"
