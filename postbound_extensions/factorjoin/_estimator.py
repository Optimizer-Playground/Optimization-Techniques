from __future__ import annotations

import json
import lzma
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, override

import numpy as np
import postbound as pb

from ..bayescard import BayesCardSpec
from ..bayescard._bn import load_network_json
from ..util import wrap_logger
from ._base import EstimatorFactory, SingleTableEstimator
from ._bayescard import BayesCard
from ._binning import KeyStatistics, bins_from_schema
from ._core import FactorJoinSpec
from ._factorgraph import FactorGraph
from ._sampling import RandomSampler

_CATALOG_NAME = "factorjoin-catalog"


def _resolve_catalog(archive: Path) -> Path | None:
    """Determines the catalog file for an archive that is either a file or a directory containing the catalog."""
    if not archive.is_dir():
        return archive
    for candidate in (f"{_CATALOG_NAME}.json.xz", f"{_CATALOG_NAME}.json"):
        if (archive / candidate).is_file():
            return archive / candidate
    return None


def _data_dir(catalog: Path) -> Path:
    """The directory of the out-of-band data of a catalog: ``<catalog name without .json/.xz>-data`` next to it."""
    name = catalog.name.removesuffix(".xz").removesuffix(".json")
    return catalog.parent / f"{name}-data"


def _write_json(path: Path, data: Any) -> None:
    """Writes JSON data, LZMA-compressed if the path ends in *.xz*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".xz":
        with path.open("w", encoding="utf-8") as f:
            pb.util.to_json_dump(data, f)
        return

    raw_dump = pb.util.to_json(data)
    if raw_dump is None:
        raise RuntimeError(f"Failed to serialize {path} to JSON")
    with path.open("wb") as f:
        f.write(lzma.compress(raw_dump.encode("utf-8")))


def _read_json(path: Path) -> Any:
    """Reads JSON data written by `_write_json`."""
    if path.suffix == ".xz":
        with path.open("rb") as f:
            return json.loads(lzma.decompress(f.read()).decode("utf-8"))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class FactorJoinEstimator(pb.CardinalityEstimator):
    """FactorJoin estimates joins by combining single-table estimates of the binned join keys (Wu et al., SIGMOD 2023).

    For every intermediate, the estimator builds the factor graph of the corresponding subquery (one variable per join
    class, one factor per table, see `FactorGraph.from_query`) and computes the probabilistic upper bound by variable
    elimination (`FactorGraph.upper_bound`). Base tables are estimated directly by their single-table estimator.

    Every intermediate is estimated by a full variable elimination. The progressive reuse of joined factors (Sec. 5.2)
    is not implemented yet. However, the single-table estimates are cached per query: all intermediates of a query
    share the filters of each table, so every key distribution only needs to be computed once per query and set of
    keys. The cache is reset in `initialize` and `cleanup`. If `calculate_estimate` is called without `initialize`,
    the cache simply lives until the next reset.

    Creating an Estimator
    ---------------------
    - `build_factorjoin` computes the binning, the MFVs and the single-table estimators (offline phase)
    - `load` re-creates an estimator that was previously persisted via `store`
    - `load_or_build` combines both: if the catalog exists, it is loaded. Otherwise, the estimator is built and its
      catalog is stored for future use.

    Parameters
    ----------
    estimators : Mapping[pb.TableReference, SingleTableEstimator]
        The single-table estimator of every (non-aliased) table.
    statistics : KeyStatistics
        The binning and MFV counts of all join keys.
    spec : FactorJoinSpec | None, optional
        The spec that the statistics and estimators were built with. It is only used to describe the estimator.
        Defaults to `FactorJoinSpec.default()`.
    """

    @staticmethod
    def load(
        archive: Path | str,
        *,
        database: pb.Database,
        estimator_factory: EstimatorFactory | None = None,
        verbose: bool | pb.util.Logger = False,
    ) -> FactorJoinEstimator:
        """Loads a previously stored catalog from disk.

        The archive should be either the catalog file itself, or a directory that contains a *factorjoin-catalog.json*
        (or *factorjoin-catalog.json.xz*). The estimator uses the spec that was stored with the catalog.

        BayesCard networks are loaded from the catalog's data directory, samplers are re-created from the spec (they do
        not store any data). Custom estimators cannot be stored, so they have to be re-built by the `estimator_factory`
        (which is only allowed for catalogs with custom estimators). Access to the database is required to parse the
        stored values according to their data type, and by the samplers and custom estimators.

        See Also
        --------
        store : inverse method to persist a catalog to disk
        """
        log = wrap_logger(verbose)
        catalog_file = _resolve_catalog(Path(archive))
        if catalog_file is None or not catalog_file.is_file():
            raise FileNotFoundError(f"No FactorJoin catalog found at {archive}")
        log(f"Loading FactorJoin catalog from {catalog_file}")
        catalog = _read_json(catalog_file)

        spec = FactorJoinSpec(**catalog["spec"])
        statistics = KeyStatistics.from_json(catalog["statistics"])
        if spec.base_estimators != "custom" and estimator_factory is not None:
            raise ValueError("Estimator factory must only be provided for catalogs with custom base estimators")
        if spec.base_estimators == "custom" and estimator_factory is None:
            raise ValueError(
                "Catalog uses custom base estimators, an estimator factory must be provided to re-build them"
            )
        if spec.base_estimators == "sampling":
            estimator_factory = RandomSampler.factory(spec)
        bayescard_spec = BayesCardSpec(**catalog["bayescard_spec"]) if spec.base_estimators == "bayescard" else None

        estimators: dict[pb.TableReference, SingleTableEstimator] = {}
        for entry in catalog["estimators"]:
            table = pb.parser.load_table_json(entry["table"])
            if table is None:
                raise ValueError(f"Invalid table in catalog: {entry['table']}")
            if bayescard_spec is not None:
                log(f"Loading BayesCard network for {table}")
                network_data = _read_json(Path(entry["network"]))
                network = load_network_json(network_data, spec=bayescard_spec, database=database)
                estimators[table] = BayesCard(network, spec=bayescard_spec)
            else:
                assert estimator_factory is not None
                log(f"Building {spec.base_estimators} estimator for {table}")
                estimators[table] = estimator_factory(table, statistics.binning, database)

        return FactorJoinEstimator(estimators, statistics=statistics, spec=spec)

    @staticmethod
    def load_or_build(
        archive: Path | str,
        *,
        database: pb.Database,
        workload: pb.Workload | None = None,
        spec: FactorJoinSpec = FactorJoinSpec.default(),
        estimator_factory: EstimatorFactory | None = None,
        bayescard_spec: BayesCardSpec | None = None,
        compressed: bool = False,
        verbose: bool | pb.util.Logger = False,
    ) -> FactorJoinEstimator:
        """Loads a previously stored catalog from disk if it exists, otherwise builds and stores a new one.

        The `spec`, `workload` and `bayescard_spec` are only used for building (see `build_factorjoin`), a loaded
        catalog uses its stored specs. The `estimator_factory` is required for custom base estimators in both cases.

        See Also
        --------
        build_factorjoin : the offline phase of FactorJoin
        load : loads a stored catalog
        """
        log = wrap_logger(verbose)
        catalog_file = _resolve_catalog(Path(archive))
        if catalog_file is not None and catalog_file.is_file():
            return FactorJoinEstimator.load(
                catalog_file, database=database, estimator_factory=estimator_factory, verbose=verbose
            )

        log(f"No FactorJoin catalog found at {archive}, building a new one")
        estimator = build_factorjoin(
            spec,
            database=database,
            workload=workload,
            estimator_factory=estimator_factory,
            bayescard_spec=bayescard_spec,
            verbose=verbose,
        )
        stored = estimator.store(archive, compressed=compressed)
        log(f"Stored FactorJoin catalog at {stored}")
        return estimator

    def __init__(
        self,
        estimators: Mapping[pb.TableReference, SingleTableEstimator],
        *,
        statistics: KeyStatistics,
        spec: FactorJoinSpec | None = None,
    ) -> None:
        super().__init__()
        self._estimators = dict(estimators)
        self._statistics = statistics
        self._spec = spec or FactorJoinSpec.default()
        self._cached_estimators = {table: _CachedEstimator(est) for table, est in self._estimators.items()}

    @property
    def estimators(self) -> Mapping[pb.TableReference, SingleTableEstimator]:
        return self._estimators

    @property
    def statistics(self) -> KeyStatistics:
        return self._statistics

    @property
    def spec(self) -> FactorJoinSpec:
        return self._spec

    def store(self, archive: Path | str, *, compressed: bool = False) -> Path:
        """Persists the statistics, the single-table estimators and the spec to disk.

        `archive` should be a full file path. Its suffix determines the format: files ending in *.xz* are compressed
        (LZMA), all others are plain JSON, regardless of `compressed`. If `archive` is a directory (or has no suffix),
        the catalog is stored as *factorjoin-catalog.json* in it, or *factorjoin-catalog.json.xz* if `compressed` is
        enabled.

        The catalog is the index of the estimator. It contains the spec, the key groups and the MFVs of all keys, which
        are small. Larger data is stored out-of-band in the data directory next to the catalog (*<catalog name>-data*)
        and linked from the catalog:

        - the binning of each key group as a NumPy archive (*binnings/group-<i>.npz*, see `Binning.store`),
        - the BayesCard network of each table as JSON (*networks/<table>.json*, compressed like the catalog).

        Samplers do not store any data, they are re-created from the spec. Custom estimators are not stored, `load`
        re-builds them from an estimator factory. The links are stored as given, i.e. relative paths are resolved
        against the working directory when loading.
        """
        archive = Path(archive)
        if not archive.suffix or archive.is_dir():
            archive = archive / (f"{_CATALOG_NAME}.json.xz" if compressed else f"{_CATALOG_NAME}.json")
        compressed = archive.suffix == ".xz"
        data_dir = _data_dir(archive)

        self._statistics.store_binnings(data_dir / "binnings")

        entries: list[pb.util.jsondict] = []
        bayescard_spec: BayesCardSpec | None = None
        for table in sorted(self._estimators, key=lambda tab: tab.identifier()):
            entry: dict[str, Any] = {"table": table}
            estimator = self._estimators[table]
            if self._spec.base_estimators == "bayescard":
                if not isinstance(estimator, BayesCard):
                    raise TypeError(f"Expected a BayesCard estimator for {table}, but got {type(estimator).__name__}")
                if bayescard_spec is not None and estimator.spec != bayescard_spec:
                    raise ValueError("All BayesCard estimators must share the same spec to be stored")
                bayescard_spec = estimator.spec
                network_file = data_dir / "networks" / f"{table.identifier()}.json{'.xz' if compressed else ''}"
                _write_json(network_file, estimator.network)  # links the stored binnings of its keys
                entry["network"] = str(network_file)
            elif self._spec.base_estimators == "sampling" and not isinstance(estimator, RandomSampler):
                raise TypeError(f"Expected a RandomSampler for {table}, but got {type(estimator).__name__}")
            entries.append(entry)

        catalog: pb.util.jsondict = {
            "spec": self._spec.describe(),
            "statistics": self._statistics,
            "estimators": entries,
        }
        if bayescard_spec is not None:
            catalog["bayescard_spec"] = bayescard_spec.describe()
        _write_json(archive, catalog)
        return archive

    @override
    def initialize(self, target_db: pb.Database, query: pb.SqlQuery) -> None:
        super().initialize(target_db, query)
        self._reset_cache()

    @override
    def cleanup(self) -> None:
        super().cleanup()
        self._reset_cache()

    @override
    def calculate_estimate(
        self, query: pb.SqlQuery, intermediate: pb.TableReference | Iterable[pb.TableReference]
    ) -> pb.Cardinality:
        """Estimates an intermediate: base tables by their single-table estimator, joins by the factor graph bound.

        The bound of a join is FactorJoin's probabilistic upper bound (`FactorGraph.upper_bound`). Intermediates that
        contain a cross product are the product of the bounds of their connected components.
        """
        subquery = pb.transform.extract_subquery(query, intermediate)
        if len(subquery.tables()) == 1:
            table = next(iter(subquery.tables()))
            estimator = self._cached_estimators.get(table.drop_alias())
            if estimator is None:
                raise ValueError(f"No estimator found for table {table.drop_alias()}")
            # same predicate as in FactorGraph.from_query, so that both share the cache
            return estimator.total_cardinality(subquery.filters_for(table))

        graph = FactorGraph.from_query(subquery, estimators=self._cached_estimators, statistics=self._statistics)
        return pb.Cardinality.of(graph.upper_bound())

    @override
    def describe(self) -> pb.util.jsondict:
        return {"name": "FactorJoin", "spec": self._spec.describe()}

    def _reset_cache(self) -> None:
        for estimator in self._cached_estimators.values():
            estimator.clear()

    @override
    def __repr__(self) -> str:
        return f"FactorJoinEstimator(tables={sorted(str(table) for table in self._estimators)})"


class _CachedEstimator:
    """Memoizes the results of a `SingleTableEstimator` per filter predicate (and set of keys).

    The returned key distributions are copies, so callers may modify them freely.
    """

    def __init__(self, estimator: SingleTableEstimator) -> None:
        self._estimator = estimator
        self._distributions: dict[tuple[pb.qal.AbstractPredicate | None, tuple[pb.ColumnReference, ...]], np.ndarray]
        self._distributions = {}
        self._cardinalities: dict[pb.qal.AbstractPredicate | None, pb.Cardinality] = {}

    def key_distribution(
        self, filters: pb.qal.AbstractPredicate | None, *, keys: Sequence[pb.ColumnReference]
    ) -> np.ndarray:
        cache_key = (filters, tuple(keys))
        distribution = self._distributions.get(cache_key)
        if distribution is None:
            distribution = self._estimator.key_distribution(filters, keys=keys)
            self._distributions[cache_key] = distribution
        return distribution.copy()

    def total_cardinality(self, filters: pb.qal.AbstractPredicate | None) -> pb.Cardinality:
        cardinality = self._cardinalities.get(filters)
        if cardinality is None:
            cardinality = self._estimator.total_cardinality(filters)
            self._cardinalities[filters] = cardinality
        return cardinality

    def clear(self) -> None:
        self._distributions.clear()
        self._cardinalities.clear()


def build_factorjoin(
    spec: FactorJoinSpec,
    *,
    database: pb.Database,
    workload: pb.Workload | None,
    estimator_factory: EstimatorFactory | None,
    bayescard_spec: BayesCardSpec | None = None,
    verbose: pb.util.Logger | bool = False,
) -> FactorJoinEstimator:
    """Builds the offline part of FactorJoin: the key binning, the key statistics and the single-table estimators.

    The binning covers all key groups of the schema (`bins_from_schema`, GBSA with ``spec.bins_k`` bins per group). The
    MFV counts are computed for all binned keys, or only for the keys that the `workload` joins on (see
    `KeyStatistics.compute`).

    Single-table estimators are built for every table of the `workload`, or for every table of the schema if no workload
    is given. Queries on tables without an estimator cannot be estimated. Which estimator is used depends on
    ``spec.base_estimators``:

    - ``"bayescard"``: a BayesCard network per table (`BayesCard.factory`). With a workload, the networks model the
      columns that the workload filters on, otherwise all columns of the table.
    - ``"sampling"``: a uniform sample per call (`RandomSampler.factory`, ``spec.sample_frac`` and
      ``spec.min_sample_size``).
    - ``"custom"``: the given `estimator_factory`.

    Parameters
    ----------
    spec : FactorJoinSpec
        The FactorJoin hyperparameters.
    database : pb.Database
        The database to build the statistics and estimators on.
    workload : pb.Workload | None
        Determines the tables that receive an estimator (and the columns of the BayesCard networks).
    estimator_factory : EstimatorFactory | None
        Builds the single-table estimators. Required for ``"custom"``, forbidden for the built-in estimators.
    bayescard_spec : BayesCardSpec | None, optional
        The hyperparameters of the BayesCard networks. Only allowed for ``"bayescard"``, defaults to
        `BayesCardSpec.default()`.
    verbose : pb.util.Logger | bool, optional
        Whether to log the construction progress.
    """
    logger = wrap_logger(verbose)

    if workload is not None:
        tables = {table.drop_alias() for table in pb.util.set_union(query.tables() for query in workload.queries())}
    else:
        tables = database.schema().tables()
    logger(f"Building FactorJoin estimator for tables: {tables}")

    if spec.base_estimators != "custom" and estimator_factory is not None:
        raise ValueError("Estimator factory must not be provided when using built-in base estimators")
    if spec.base_estimators != "bayescard" and bayescard_spec is not None:
        logger("Ignoring BayesCard spec since we are not building BayesCard base estimators.")

    if spec.base_estimators == "custom":
        if estimator_factory is None:
            raise ValueError("Estimator factory must be provided when using custom base estimators")
    elif spec.base_estimators == "bayescard":
        bayescard_spec = bayescard_spec or BayesCardSpec.default()
        estimator_factory = BayesCard.factory(workload, spec=bayescard_spec, verbose=verbose)
    elif spec.base_estimators == "sampling":
        estimator_factory = RandomSampler.factory(spec)
    else:
        raise ValueError(f"Unknown base estimator: {spec.base_estimators}")

    start = time.perf_counter()
    logger(f"Determining key bins (k={spec.bins_k})")
    binning = bins_from_schema(database.schema(), spec=spec, database=database)
    logger(f"Binned {len(binning)} keys in {time.perf_counter() - start:.1f} s")
    statistics = KeyStatistics.compute(binning, database=database, workload=workload, verbose=verbose)

    estimators: dict[pb.TableReference, SingleTableEstimator] = {}
    for table in sorted(tables, key=lambda tab: tab.identifier()):
        table_start = time.perf_counter()
        logger(f"Building {spec.base_estimators} estimator for {table}")
        estimators[table] = estimator_factory(table, binning, database)
        logger(f"Built estimator for {table} in {time.perf_counter() - table_start:.1f} s")

    logger(f"FactorJoin estimator built in {time.perf_counter() - start:.1f} s")
    return FactorJoinEstimator(estimators, statistics=statistics, spec=spec)
