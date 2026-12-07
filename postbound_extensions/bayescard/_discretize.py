from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Protocol

import numpy as np
import postbound as pb

from ..util import make_json_parser
from ._core import BayesCardSpec

BayesCardType = Literal["boolean", "continuous", "categorical"]


def is_numeric_column(column: pb.ColumnReference, *, schema: pb.db.DatabaseSchema) -> bool:
    dtype = schema.datatype(column).lower()
    if dtype.startswith(("decimal", "numeric")):
        return True
    return dtype in {"int", "integer", "float", "double", "real", "smallint", "bigint", "tinyint", "double precision"}


def is_timelike_column(column: pb.ColumnReference, *, schema: pb.db.DatabaseSchema) -> bool:
    dtype = schema.datatype(column).lower()
    return dtype in {"date", "datetime", "timestamp", "time", "timestamp with time zone", "timestamp without time zone"}


def detect_target_type(column: pb.ColumnReference, *, spec: BayesCardSpec, database: pb.Database) -> BayesCardType:
    if not pb.ColumnReference.assert_bound(column):
        raise pb.UnboundColumnError(column)

    statistics_catalog = pb.db.PreciseStatistics(database)
    total_card = int(statistics_catalog.total_rows(column.table))
    n_distinct = statistics_catalog.num_distinct(column)

    numeric_col = is_numeric_column(column, schema=database.schema())
    timelike_col = is_timelike_column(column, schema=database.schema())

    # This mirrors the logic from the reference implementation, it is not detailed in the Paper.
    if n_distinct == 2:
        return "boolean"

    if not numeric_col and not timelike_col:
        return "categorical"

    if n_distinct >= (total_card / 20) or n_distinct > spec.categorical_threshold:
        return "continuous"

    return "categorical"


class ColumnDiscretizer[T](Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def null_code(self) -> int: ...

    def discretize(self, value: T) -> int: ...

    def discretize_batch(self, values: Sequence[T]) -> np.ndarray: ...

    def __json__(self) -> pb.util.jsondict:
        """Serializes the discretizer. The result must contain a ``"type"`` key with a registered loader."""
        ...


type ValueParser = Callable[[Any], Any]
type DiscretizerLoader = Callable[[dict, ValueParser], ColumnDiscretizer]
_DISCRETIZER_LOADERS: dict[str, DiscretizerLoader] = {}


def register_discretizer_loader(kind: str, loader: DiscretizerLoader) -> None:
    """Makes a custom discretizer (e.g. FactorJoin's bucketization) loadable via `load_discretizer_json`.

    The `loader` receives the JSON data of the discretizer and a parser that restores the column's values from their
    JSON representation.
    """
    _DISCRETIZER_LOADERS[kind] = loader


def load_discretizer_json(
    json_data: dict | str, *, column: pb.ColumnReference, database: pb.Database
) -> ColumnDiscretizer:
    """Re-creates a discretizer from its JSON representation (see the ``__json__`` methods).

    The database is required to determine the column's data type, which is used to parse the stored values.
    """
    if isinstance(json_data, str):
        json_data = json.loads(json_data)
    kind = json_data["type"]
    loader = _DISCRETIZER_LOADERS.get(kind)
    if loader is None:
        raise ValueError(f"No loader registered for discretizer type '{kind}' (column {column})")
    parser = make_json_parser(database.schema().datatype(column))
    return loader(json_data, parser)


def _json_value(value: Any) -> Any:
    """Converts numpy scalars to plain Python values, such that PostBOUND's JSON encoder can handle them."""
    return value.item() if isinstance(value, np.generic) else value


def _json_values(values: Sequence[Any] | np.ndarray) -> list:
    return [_json_value(value) for value in values]


def _numpy_target_dtype(column: pb.ColumnReference, *, schema_or_type: pb.db.DatabaseSchema | str) -> np.dtype:
    """Determines the numpy dtype to represent the values of a column.

    Strings use the variable-width `StringDType`. Letting numpy infer the type instead would produce a fixed-width
    unicode array that pads every value to the longest string in the column.
    Types without an exact numpy representation (e.g. decimals or timestamps with time zone) fall back to `object`,
    which keeps the original Python values and compares them in Python.
    """
    if isinstance(schema_or_type, pb.db.DatabaseSchema):
        dtype = schema_or_type.datatype(column)
    else:
        dtype = schema_or_type
    dtype = dtype.split("(", 1)[0].strip()  # drop type parameters, e.g. varchar(255) or decimal(18,3)

    match dtype:
        case "varchar" | "character varying" | "text" | "char" | "character" | "bpchar" | "string":
            return np.dtypes.StringDType()
        case "tinyint" | "int1":
            return np.dtype(np.int8)
        case "smallint" | "int2":
            return np.dtype(np.int16)
        case "integer" | "int" | "int4":
            return np.dtype(np.int32)
        case "bigint" | "int8":
            return np.dtype(np.int64)
        case "utinyint":
            return np.dtype(np.uint8)
        case "usmallint":
            return np.dtype(np.uint16)
        case "uinteger":
            return np.dtype(np.uint32)
        case "ubigint":
            return np.dtype(np.uint64)
        case "real" | "float" | "float4":
            return np.dtype(np.float32)
        case "double" | "double precision" | "float8":
            return np.dtype(np.float64)
        case "boolean" | "bool":
            return np.dtype(np.bool_)
        case "date":
            return np.dtype("datetime64[D]")
        case "timestamp" | "timestamp without time zone" | "datetime":
            return np.dtype("datetime64[us]")
        case _:
            # decimal/numeric (float64 would lose precision at the bucket boundaries), timestamp with time zone
            # (numpy has no time zone support), hugeint, intervals, etc.
            return np.dtype(object)


def _dtype_json(dtype: np.dtype) -> str:
    # StringDType has no string representation that np.dtype() understands, so it gets its own marker
    return "string" if isinstance(dtype, np.dtypes.StringDType) else dtype.str


def _load_dtype_json(dtype: str) -> np.dtype:
    return np.dtypes.StringDType() if dtype == "string" else np.dtype(dtype)


def fetch_value_frequencies(
    column: pb.ColumnReference, *, database: pb.Database, exclude_nulls: bool = False
) -> list[tuple]:
    """Computes the frequency of every distinct value of `column`, ordered by value (``(value, freq)`` pairs)."""
    if not pb.ColumnReference.assert_bound(column):
        raise pb.UnboundColumnError(column)

    select_clause = pb.qal.Select([pb.qal.Projection.column(column), pb.qal.Projection.count_star("freq")])
    from_clause = pb.qal.From.create_for(column.table)
    where_clause = pb.qal.Where(pb.qal.as_predicate(column, "IS NOT NULL")) if exclude_nulls else None
    group_clause = pb.qal.GroupBy.create_for(column)
    order_clause = pb.qal.OrderBy.create_for(column)
    sql = pb.qal.as_query(select_clause, from_clause, where_clause, group_clause, order_clause)

    result_set = database.execute_query(sql, raw=True)
    assert result_set is not None
    return [tuple(row) for row in result_set]


class BooleanDiscretizer[T]:
    @staticmethod
    def create_online(
        column: pb.ColumnReference, *, spec: BayesCardSpec, database: pb.Database
    ) -> BooleanDiscretizer[T]:
        if not pb.ColumnReference.assert_bound(column):
            raise pb.UnboundColumnError(column)

        select_clause = pb.qal.Select.create_for(column)
        from_clause = pb.qal.From.create_for(column.table)
        where_clause = pb.qal.Where(pb.qal.as_predicate(column, "IS NOT NULL"))
        order_clause = pb.qal.OrderBy.create_for(column)
        limit_clause = pb.qal.Limit(limit=1)
        sql = pb.qal.as_query(select_clause, from_clause, where_clause, order_clause, limit_clause)

        result_set = database.execute_query(sql, raw=True)
        assert result_set

        true_val = result_set[0][0]
        return BooleanDiscretizer(true_val)

    def __init__(self, true_val: T) -> None:
        self._true_val = true_val

    @property
    def shape(self) -> tuple[int, ...]:
        return (3,)

    @property
    def null_code(self) -> int:
        return 2

    def discretize(self, value: T) -> int:
        if value is None:
            return 2
        return 1 if value == self._true_val else 0

    def discretize_batch(self, values: Sequence[T]) -> np.ndarray:
        return np.array([2 if value is None else (1 if value == self._true_val else 0) for value in values], dtype=int)

    def __json__(self) -> pb.util.jsondict:
        return {"type": "boolean", "true_value": _json_value(self._true_val)}

    @staticmethod
    def _load_json(json_data: dict, parser: ValueParser) -> BooleanDiscretizer:
        return BooleanDiscretizer(parser(json_data["true_value"]))


class CategoricalDiscretizer[T]:
    @staticmethod
    def create_online(
        column: pb.ColumnReference, *, spec: BayesCardSpec, database: pb.Database
    ) -> CategoricalDiscretizer[T]:
        if not pb.ColumnReference.assert_bound(column):
            raise pb.UnboundColumnError(column)

        statistics_catalog = pb.db.PreciseStatistics(database)
        total_card = int(statistics_catalog.total_rows(column.table))
        null_frac = statistics_catalog.null_frac(column)

        mcvs = statistics_catalog.most_common_values(column, k=spec.mcv_size)
        mcv_labels = {value: idx for idx, value in enumerate(mcvs.values)}
        total_mcv_freq = sum(mcvs.frequencies)

        result_set = fetch_value_frequencies(column, database=database)
        return CategoricalDiscretizer.from_frequencies(
            result_set,
            column=column,
            mcv_labels=mcv_labels,
            total_mcv_freq=total_mcv_freq,
            null_frac=null_frac,
            total_card=total_card,
            database=database,
            spec=spec,
        )

    @staticmethod
    def from_frequencies(
        result_set: Sequence[tuple],
        *,
        column: pb.ColumnReference,
        mcv_labels: Mapping[T, int],
        total_mcv_freq: int,
        null_frac: float,
        total_card: int,
        database: pb.Database,
        spec: BayesCardSpec,
    ) -> CategoricalDiscretizer[T]:
        """Builds the discretizer from the ``(value, freq)`` pairs of the column, ordered by value."""
        dtype = _numpy_target_dtype(column, schema_or_type=database.schema())
        if not result_set:
            return CategoricalDiscretizer(mcv_labels, [], dtype=dtype)

        remaining_freq = ((1 - null_frac) * total_card) - total_mcv_freq
        per_bucket_freq = remaining_freq // spec.categorical_bins

        current_freq = 0
        rare_bins: list[T] = []
        for rare_val, rare_freq in result_set:
            if rare_val in mcv_labels or rare_val is None:
                continue

            current_freq += rare_freq
            if current_freq >= per_bucket_freq:
                rare_bins.append(rare_val)
                current_freq = 0

        final_rare_val = next(
            (val for val, _ in reversed(result_set) if val not in mcv_labels and val is not None), None
        )
        if rare_bins and final_rare_val is not None and rare_bins[-1] != final_rare_val:
            rare_bins.append(final_rare_val)

        return CategoricalDiscretizer(mcv_labels, rare_bins, dtype=dtype)

    def __init__(
        self, mcv_labels: Mapping[T, int], rare_bins: Sequence[T] | np.ndarray, *, dtype: np.dtype | None = None
    ) -> None:
        """`dtype` is the numpy type of the column's values (see `_numpy_target_dtype`).

        Without it, the values are kept as Python objects. We never let numpy infer the type, because for strings it
        would create a fixed-width array padded to the longest value (hundreds of GiB for long text columns).
        """
        self._mcv_labels = mcv_labels
        self._rare_offset = max(mcv_labels.values(), default=-1) + 1
        self._rare_bins = np.array(rare_bins, dtype=dtype if dtype is not None else object)
        self._null_code = self._rare_offset + len(rare_bins) + 1

    @property
    def shape(self) -> tuple[int, ...]:
        # +1 for overflow code +1 for NULL
        return (len(self._mcv_labels) + len(self._rare_bins) + 2,)

    @property
    def null_code(self) -> int:
        return self._null_code

    def discretize(self, value: T) -> int:
        if value is None:
            return self._null_code

        mcv_key = self._mcv_labels.get(value)
        if mcv_key is not None:
            return mcv_key

        rare_idx = np.searchsorted(self._rare_bins, value, side="left")  # type: ignore
        return self._rare_offset + rare_idx

    def discretize_batch(self, values: Sequence[T]) -> np.ndarray:
        keys = np.empty(len(values), dtype=int)
        rare_pos: list[int] = []
        rare_vals: list[T] = []
        for i, value in enumerate(values):
            if value is None:
                keys[i] = self._null_code
                continue

            mcv_key = self._mcv_labels.get(value)
            if mcv_key is not None:
                keys[i] = mcv_key
                continue

            rare_pos.append(i)
            rare_vals.append(value)

        if rare_vals:
            needles = np.array(rare_vals, dtype=self._rare_bins.dtype)
            keys[rare_pos] = self._rare_offset + np.searchsorted(self._rare_bins, needles, side="left")
        return keys

    def __json__(self) -> pb.util.jsondict:
        return {
            "type": "categorical",
            "dtype": _dtype_json(self._rare_bins.dtype),
            "mcvs": [[_json_value(value), code] for value, code in self._mcv_labels.items()],
            "rare_bins": _json_values(self._rare_bins),
        }

    @staticmethod
    def _load_json(json_data: dict, parser: ValueParser) -> CategoricalDiscretizer:
        mcv_labels = {parser(value): code for value, code in json_data["mcvs"]}
        rare_bins = [parser(value) for value in json_data["rare_bins"]]
        dtype = _load_dtype_json(json_data.get("dtype", "object"))  # catalogs stored before the dtype was recorded
        return CategoricalDiscretizer(mcv_labels, rare_bins, dtype=dtype)


class ContinuousDiscretizer[T]:
    @staticmethod
    def create_online(
        column: pb.ColumnReference, *, spec: BayesCardSpec, database: pb.Database
    ) -> ContinuousDiscretizer[T]:
        if not pb.ColumnReference.assert_bound(column):
            raise pb.UnboundColumnError(column)

        result_set = fetch_value_frequencies(column, database=database, exclude_nulls=True)
        if not result_set:
            return ContinuousDiscretizer([])

        values, frequencies = zip(*result_set)
        quantiles = np.linspace(0, 1, spec.quantile_bins + 1)
        cum_freqs = np.cumsum(frequencies)
        exact_quantiles = cum_freqs / cum_freqs[-1]

        indexes = np.searchsorted(quantiles, exact_quantiles, side="right")
        bin_edges = np.array(values)[np.unique(indexes, return_index=True)[1]]
        if bin_edges[-1] != values[-1]:
            bin_edges = np.append(bin_edges, values[-1])

        return ContinuousDiscretizer(bin_edges)

    def __init__(self, bins: Sequence[T] | np.ndarray) -> None:
        self._bins = np.array(bins)
        self._null_code = len(bins) + 1

    @property
    def edges(self) -> np.ndarray:
        """The (inclusive) upper bin edges. Code 0 is [edges[0], edges[0]], code i > 0 is (edges[i-1], edges[i]],
        code len(edges) is the overflow bin for unseen larger values."""
        return self._bins

    @property
    def shape(self) -> tuple[int, ...]:
        # +1 for overflow code +1 for NULL
        return (len(self._bins) + 2,)

    @property
    def null_code(self) -> int:
        return self._null_code

    def discretize(self, value: T) -> int:
        if value is None:
            return self._null_code

        idx = np.searchsorted(self._bins, value, side="left")  # type: ignore
        return idx

    def discretize_batch(self, values: Sequence[T]) -> np.ndarray:
        null_mask = np.fromiter((value is None for value in values), dtype=bool, count=len(values))
        keys = np.full(len(values), self._null_code, dtype=int)
        non_null = [val for val in values if val is not None]
        if non_null:
            keys[~null_mask] = np.searchsorted(self._bins, non_null, side="left")  # type: ignore
        return keys

    def __json__(self) -> pb.util.jsondict:
        return {"type": "continuous", "edges": _json_values(self._bins)}

    @staticmethod
    def _load_json(json_data: dict, parser: ValueParser) -> ContinuousDiscretizer:
        return ContinuousDiscretizer([parser(value) for value in json_data["edges"]])


register_discretizer_loader("boolean", BooleanDiscretizer._load_json)
register_discretizer_loader("categorical", CategoricalDiscretizer._load_json)
register_discretizer_loader("continuous", ContinuousDiscretizer._load_json)
