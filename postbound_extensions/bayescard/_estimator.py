"""Central PostBOUND interface to BayesCard"""

from __future__ import annotations

import json
import lzma
import time
import warnings
from collections.abc import Iterable, Mapping
from datetime import timedelta
from pathlib import Path
from typing import override

import numpy as np
import postbound as pb

from ..util import wrap_logger
from ._bn import BayesNetwork, Predicate2EvidenceWalker, build_network, load_network_json
from ._core import BayesCardSchema, BayesCardSpec, infer_schema
from ._sampling import progressive_sampling

_CATALOG_NAME = "bayescard-catalog"


def _resolve_catalog(archive: Path) -> Path | None:
    """Determines the catalog file for an archive that is either a file or a directory containing the catalog."""
    if not archive.is_dir():
        return archive
    for candidate in (f"{_CATALOG_NAME}.json.xz", f"{_CATALOG_NAME}.json"):
        if (archive / candidate).is_file():
            return archive / candidate
    return None


class BayesCardEstimator(pb.CardinalityEstimator):
    """Single-table BayesCard estimates.

    Creating an Estimator
    ---------------------
    - `from_schema` builds the networks described by a `BayesCardSchema`
    - `infer_from` derives the schema from a workload (see `infer_schema`) and builds the networks
    - `load` re-creates an estimator that was previously persisted via `store`
    - `load_or_build` combines all of the above: if the catalog exists, it is loaded. Otherwise, the networks are built
      and the catalog is stored for future use.

    Parameters
    ----------
    networks : Mapping[pb.TableReference, BayesNetwork]
        The Bayes network of each (non-aliased) base table.
    spec : BayesCardSpec | None, optional
        Configures the inference (`inference`, `n_inference_samples`, `hard_sample`, `seed`). Should be the same spec
        that was used to build the networks. Defaults to `BayesCardSpec.default()`.
    """

    @staticmethod
    def from_schema(
        schema: BayesCardSchema,
        *,
        database: pb.Database,
        spec: BayesCardSpec = BayesCardSpec.default(),
        verbose: bool | pb.util.Logger = False,
    ) -> BayesCardEstimator:
        """Builds the networks for all tables of the `schema`."""
        log = wrap_logger(verbose)
        start = time.perf_counter()
        networks: dict[pb.TableReference, BayesNetwork] = {}
        for table in schema:
            log(f"Building Bayes network for {table}")
            networks[table] = build_network(table, spec=spec, schema=schema, database=database, verbose=verbose)
        construction_time = timedelta(seconds=time.perf_counter() - start)
        return BayesCardEstimator(networks, spec=spec, construction_time=construction_time)

    @staticmethod
    def infer_from(
        workload: pb.Workload,
        *,
        database: pb.Database,
        spec: BayesCardSpec = BayesCardSpec.default(),
        verbose: bool | pb.util.Logger = False,
    ) -> BayesCardEstimator:
        """Builds networks for all columns that are filtered by the `workload` (see `infer_schema`)."""
        schema = infer_schema(workload)
        return BayesCardEstimator.from_schema(schema, database=database, spec=spec, verbose=verbose)

    @staticmethod
    def load(
        archive: Path | str, *, database: pb.Database, verbose: bool | pb.util.Logger = False
    ) -> BayesCardEstimator:
        """Loads a previously stored catalog from disk.

        The archive should be either the catalog file itself, or a directory that contains a *bayescard-catalog.json*
        (or *bayescard-catalog.json.xz*). Access to the database is required to parse the column values based on
        their data type. The estimator uses the spec that was stored with the catalog.

        See Also
        --------
        store : inverse method to persist a catalog to disk
        """
        log = wrap_logger(verbose)
        resolved = _resolve_catalog(Path(archive))
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(f"No BayesCard catalog found at {archive}")
        log(f"Loading BayesCard catalog from {archive}")

        if resolved.suffix == ".xz":
            with resolved.open("rb") as f:
                catalog = json.loads(lzma.decompress(f.read()).decode("utf-8"))
        elif resolved.name.endswith(".json"):
            with resolved.open("r", encoding="utf-8") as f:
                catalog = json.load(f)
        else:
            raise ValueError(f"No suitable parser for catalog {archive}")

        spec = BayesCardSpec(**catalog["spec"])
        networks: dict[pb.TableReference, BayesNetwork] = {}
        for network_data in catalog["networks"]:
            network = load_network_json(network_data, spec=spec, database=database)
            networks[network.table] = network

        construction_time = catalog.get("construction_time_s")
        if construction_time is not None:
            construction_time = timedelta(seconds=construction_time)
        return BayesCardEstimator(networks, spec=spec, construction_time=construction_time)

    @staticmethod
    def load_or_build(
        archive: Path | str,
        *,
        database: pb.Database,
        workload: pb.Workload | None = None,
        schema: BayesCardSchema | None = None,
        spec: BayesCardSpec = BayesCardSpec.default(),
        compressed: bool = False,
        verbose: bool | pb.util.Logger = False,
    ) -> BayesCardEstimator:
        """Loads a previously stored catalog from disk if it exists, otherwise builds and stores a new one.

        If the catalog needs to be built, an explicit `schema` takes precedence over the `workload`, from which the
        schema is inferred otherwise. One of them has to be given. The `spec` is only used for building, a loaded
        catalog uses its stored spec.

        See Also
        --------
        from_schema : For building networks according to an explicit schema
        infer_from : For building networks tailored to a specific workload
        """
        log = wrap_logger(verbose)
        catalog = _resolve_catalog(Path(archive))
        if catalog is not None and catalog.is_file():
            return BayesCardEstimator.load(catalog, database=database, verbose=verbose)

        log(f"No BayesCard catalog found at {archive}, building a new one")
        if schema is not None:
            estimator = BayesCardEstimator.from_schema(schema, database=database, spec=spec, verbose=verbose)
        elif workload is not None:
            estimator = BayesCardEstimator.infer_from(workload, database=database, spec=spec, verbose=verbose)
        else:
            raise ValueError("Either a schema or a workload is required to build a new BayesCard catalog")

        stored = estimator.store(archive, compressed=compressed)
        log(f"Stored BayesCard catalog at {stored}")
        return estimator

    def __init__(
        self,
        networks: Mapping[pb.TableReference, BayesNetwork],
        *,
        spec: BayesCardSpec | None = None,
        construction_time: timedelta | None = None,
    ) -> None:
        super().__init__()
        self._nets = dict(networks)
        self._spec = spec or BayesCardSpec.default()
        self._rng = np.random.default_rng(self._spec.seed)
        self._construction_time = construction_time

    @property
    def spec(self) -> BayesCardSpec:
        return self._spec

    @property
    def networks(self) -> Mapping[pb.TableReference, BayesNetwork]:
        return dict(self._nets)

    @property
    def construction_time(self) -> timedelta | None:
        """The time it took to build all networks. Unknown if the estimator was created from pre-built networks."""
        return self._construction_time

    def store(self, archive: Path | str, *, compressed: bool = False) -> Path:
        """Persists all networks and the spec to disk.

        `archive` should be a full file path. Its suffix determines the format: files ending in *.xz* are compressed
        (LZMA), all others are plain JSON, regardless of `compressed`. If `archive` is a directory (or has no suffix),
        the catalog is stored as *bayescard-catalog.json* in it, or *bayescard-catalog.json.xz* if `compressed` is
        enabled. This keeps `store` and `load` consistent: `load` also decides by the suffix.
        """
        archive = Path(archive)
        if not archive.suffix or archive.is_dir():
            archive = archive / (f"{_CATALOG_NAME}.json.xz" if compressed else f"{_CATALOG_NAME}.json")
        compressed = archive.suffix == ".xz"
        archive.parent.mkdir(parents=True, exist_ok=True)

        if not compressed:
            with archive.open("w", encoding="utf-8") as f:
                pb.util.to_json_dump(self, f)
            return archive

        raw_dump = pb.util.to_json(self)
        if raw_dump is None:
            raise RuntimeError("Failed to serialize BayesCard catalog to JSON")
        with archive.open("wb") as f:
            f.write(lzma.compress(raw_dump.encode("utf-8")))
        return archive

    @override
    def calculate_estimate(
        self, query: pb.SqlQuery, intermediate: pb.TableReference | Iterable[pb.TableReference]
    ) -> pb.Cardinality:
        subquery = pb.transform.extract_subquery(query, intermediate)
        tables = subquery.tables()
        if len(tables) != 1:
            return pb.Cardinality.unknown()

        base_table = next(iter(tables))
        return self._estimate_base_table(base_table, subquery)

    @override
    def estimate_cardinalities(self, query: pb.SqlQuery) -> pb.PlanParameterization:
        params = pb.PlanParameterization()

        for table in query.tables():
            params.add_cardinality([table], self._estimate_base_table(table, query))

        return params

    @override
    def describe(self) -> pb.util.jsondict:
        return {"name": "BayesCard", "spec": self._spec.describe()}

    def _estimate_base_table(self, table: pb.TableReference, query: pb.SqlQuery) -> pb.Cardinality:
        bayes_net = self._nets.get(table.drop_alias())
        if bayes_net is None:
            warnings.warn(
                f"No Bayes network found for table {table.drop_alias()}, cardinality is unknown", stacklevel=3
            )
            return pb.Cardinality.unknown()

        filters = query.filters_for(table)
        if filters is None:
            return bayes_net.total_cardinality()

        evidence = Predicate2EvidenceWalker(bayes_net).translate(filters)
        if self._spec.inference == "exact":
            return bayes_net.estimate_cardinality(evidence)

        estimate = progressive_sampling(bayes_net, evidence, spec=self._spec, rng=self._rng)
        return pb.Cardinality.of(estimate)

    @override
    def __json__(self) -> pb.util.jsondict:
        return {
            "spec": self._spec,
            "construction_time_s": self._construction_time,
            "networks": list(self._nets.values()),
        }
