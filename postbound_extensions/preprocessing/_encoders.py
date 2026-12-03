from __future__ import annotations

import datetime
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, assert_never, override

import numpy as np
import pandas as pd
import postbound as pb

from ..util import distinct_values_query, min_max_values_query, wrap_logger


def _build_text_encoder(
    column: pb.BoundColumnReference,
    dtype: str,
    *,
    database: pb.Database,
    log: pb.util.Logger,
) -> TextEncoder:
    log("Encoding", column, f"(dtype={dtype})")
    enc = TextEncoder(column, dtype)

    log("Fetching distinct values for", column)
    result_set = database.execute_query(distinct_values_query(column), raw=True)
    if not result_set:
        raise RuntimeError(f"No distinct values found for {column}")

    log("Fitting encoder for", column)
    enc.fit([row[0] for row in result_set], prepare_values=True)

    return enc


def _build_numeric_encoder(
    column: pb.BoundColumnReference,
    dtype: str,
    *,
    database: pb.Database,
    log: pb.util.Logger,
) -> NumericEncoder:
    log("Encoding", column, f"(dtype={dtype})")
    enc = NumericEncoder(column, dtype)

    log("Fetching min/max values for", column)
    min_val, max_val = database.execute_query(min_max_values_query(column), raw=True)[0]

    log("Fitting encoder for", column)
    # we still prepare_values because we might encounter a column that only contains NULL values
    enc.fit([min_val, max_val], prepare_values=True)

    return enc


def _build_datetime_encoder(
    column: pb.BoundColumnReference,
    dtype: str,
    *,
    date_only: bool,
    database: pb.Database,
    log: pb.util.Logger,
) -> DateTimeEncoder:
    log("Encoding", column, f"(dtype={dtype})")
    enc = DateTimeEncoder(column, dtype, date_only=date_only)

    log("Fetching min/max values for", column)
    min_val, max_val = database.execute_query(min_max_values_query(column), raw=True)[0]

    log("Fitting encoder for", column)
    # we still prepare_values because we might encounter a column that only contains NULL values
    enc.fit([min_val, max_val], prepare_values=True)

    return enc


class ColumnEncoder[T](ABC):
    @staticmethod
    def online(
        column: pb.ColumnReference,
        *,
        database: pb.Database,
        verbose: bool | pb.util.Logger = False,
    ) -> ColumnEncoder:
        log = wrap_logger(verbose)
        if not pb.ColumnReference.assert_bound(column):
            raise pb.UnboundColumnError(column)

        datatype = database.schema().datatype(column)
        match datatype.lower():
            case "integer" | "smallint" | "bigint" | "numeric" | "real" | "double precision" | "double" | "decimal":
                enc = _build_numeric_encoder(column, datatype, database=database, log=log)
            case "character varying" | "varchar" | "text":
                enc = _build_text_encoder(column, datatype, database=database, log=log)
            case "timestamp without time zone" | "timestamp":  # Postgres | DuckDB
                enc = _build_datetime_encoder(
                    column,
                    datatype,
                    date_only=False,
                    database=database,
                    log=log,
                )
            case "date":
                enc = _build_datetime_encoder(
                    column,
                    datatype,
                    date_only=True,
                    database=database,
                    log=log,
                )
            case _:
                raise TypeError(
                    f"Missing encoder for dtype '{datatype}' on column {column.table.full_name}.{column.name}"
                )

        return enc

    @staticmethod
    def initialize(column: pb.ColumnReference, dtype: str) -> ColumnEncoder:
        if not pb.ColumnReference.assert_bound(column):
            raise pb.UnboundColumnError(column)

        match dtype.lower():
            case "integer" | "smallint" | "bigint" | "numeric" | "real" | "double precision" | "double" | "decimal":
                return NumericEncoder(column, dtype)
            case "character varying" | "varchar" | "text":
                return TextEncoder(column, dtype)
            case "timestamp without time zone" | "timestamp":  # Postgres | DuckDB
                return DateTimeEncoder(column, dtype, date_only=False)
            case "date":
                return DateTimeEncoder(column, dtype, date_only=True)
            case _:
                raise TypeError(f"Missing encoder for dtype '{dtype}' on column {column.table.full_name}.{column.name}")

    def __init__(self, column: pb.BoundColumnReference, dtype: str) -> None:
        self.column = column
        self.dtype = dtype.lower()
        self.values: np.ndarray | None = None

    @abstractmethod
    def fit(self, values: Sequence[T], *, prepare_values: bool = True) -> None: ...

    @abstractmethod
    def encode_single(self, value: T) -> np.ndarray: ...

    @abstractmethod
    def encode_batch(self, values: Iterable[T]) -> np.ndarray: ...

    @abstractmethod
    def decode(self, vec: np.ndarray) -> T | None: ...

    def store(self, target_dir: Path) -> Path:
        if self.values is None:
            raise RuntimeError("Encoder not fitted yet")
        series = pd.Series(self.values.reshape(-1))
        target_dir.mkdir(parents=True, exist_ok=True)
        target_file = target_dir / f"{self.column.table.full_name}.hdf5"
        series.to_hdf(target_file, key=self.column.name, mode="a")
        return target_file

    def load(self, source_file: Path) -> None:
        series = pd.read_hdf(source_file, key=self.column.name)
        self.fit(series, prepare_values=False)

    @override
    def __repr__(self) -> str:
        return f"ColumnEncoder(column={self.column}, dtype={self.dtype})"

    @override
    def __str__(self) -> str:
        prefix = self.__repr__()
        if self.values is None:
            return f"{prefix} [not fitted]"

        n_vals = len(self.values) if self.values is not None else 0
        return f"{prefix} [fitted on {n_vals} values]"


class NumericEncoder(ColumnEncoder):
    def __init__(self, column: pb.BoundColumnReference, dtype: str) -> None:
        super().__init__(column, dtype)
        self._min_val = None
        self._max_val = None

    @override
    def fit(self, values: Sequence[int | float], *, prepare_values: bool = True) -> None:
        arr = np.array(values).reshape(-1, 1)
        if prepare_values and arr.dtype == "object":
            # if the array is not of object type, it can't contain None values, so we can skip this step
            arr[arr == None] = np.nan
            arr = arr.astype(float)
        self.values = arr
        self._min_val = np.nanmin(arr)
        self._max_val = np.nanmax(arr)

    @override
    def encode_single(self, value: float) -> np.ndarray:
        if self._min_val is None or self._max_val is None:
            raise ValueError("Encoder not fitted yet")
        if self._min_val == self._max_val:
            # if the min and max values are the same, we can't normalize the value, so we return 0.0
            return np.array([[0.0]])

        value = np.nan if value is None else value
        encoded = (value - self._min_val) / (self._max_val - self._min_val)
        return np.array([[encoded]])

    @override
    def encode_batch(self, values: Iterable[int | float]) -> np.ndarray:
        if self._min_val is None or self._max_val is None:
            raise ValueError("Encoder not fitted yet")

        arr = np.array([np.nan if v is None else v for v in values]).reshape(-1, 1)

        if self._min_val == self._max_val:
            # if the min and max values are the same, we can't normalize the value, so we return 0.0
            return np.zeros_like(arr)

        encoded = (arr - self._min_val) / (self._max_val - self._min_val)
        return encoded

    @override
    def decode(self, vec: np.ndarray) -> int | float | None:
        if self._min_val is None or self._max_val is None:
            raise ValueError("Encoder not fitted yet")
        decoded = vec * (self._max_val - self._min_val) + self._min_val
        unwrapped = decoded[0][0]
        return None if np.isnan(unwrapped) else unwrapped


class TextEncoder(ColumnEncoder):
    def __init__(self, column: pb.BoundColumnReference, dtype: str) -> None:
        super().__init__(column, dtype)
        self._max_values = 0

    @override
    def fit(self, values: Sequence[str], *, prepare_values: bool = True) -> None:
        arr = np.array(values, dtype="object")
        if prepare_values:
            arr[arr == None] = "__POSTBOUND_NULL_PLACEHOLDER__"

        # Sort the values to ensure consistent encoding and decoding
        # different database systems use different orderings of text values (dependent on collation settings), so we need
        # to ensure that our order is consistent. The easiest way to do this is to enforce the ordering ourselves.
        self.values = np.sort(arr)

        self._max_values = len(values)

    @override
    def encode_single(self, value: str) -> np.ndarray:
        if self.values is None:
            raise ValueError("Encoder not fitted yet")
        value = "__POSTBOUND_NULL_PLACEHOLDER__" if value is None else value
        idx = np.searchsorted(self.values, value)
        return np.array([[idx / self._max_values]])

    @override
    def encode_batch(self, values: Iterable[str]) -> np.ndarray:
        if self.values is None:
            raise ValueError("Encoder not fitted yet")
        arr = np.array(values, dtype="object")
        arr[arr == None] = "__POSTBOUND_NULL_PLACEHOLDER__"
        idxs = np.searchsorted(self.values, arr)
        return (idxs / self._max_values).reshape(-1, 1)

    @override
    def decode(self, vec: np.ndarray) -> str | None:
        if self.values is None:
            raise ValueError("Encoder not fitted yet")
        idx = int(vec[0][0] * self._max_values)
        if idx < 0 or idx >= len(self.values):
            raise ValueError(f"Encoded value {vec} is out of bounds for decoder")
        unwrapped = self.values[idx][0]
        return None if unwrapped == "__POSTBOUND_NULL_PLACEHOLDER__" else unwrapped


def _timestamp(value: datetime.datetime | datetime.date | str | None) -> float:
    match value:
        case datetime.datetime():
            return value.timestamp()
        case datetime.date():
            return datetime.datetime.combine(value, datetime.time()).timestamp()
        case str():
            # Filter values in SQL queries are usually plain literals, e.g. '2010-09-14 11:59:07' in
            # CAST('2010-09-14 11:59:07' AS timestamp). fromisoformat() handles dates and timestamps.
            return datetime.datetime.fromisoformat(value).timestamp()
        case None:
            return np.nan
        case _:
            assert_never(value)
            raise TypeError(f"Cannot interpret {value!r} ({type(value).__name__}) as a date/timestamp")


class DateTimeEncoder(ColumnEncoder):
    def __init__(self, column: pb.BoundColumnReference, dtype: str, *, date_only: bool) -> None:
        super().__init__(column, dtype)
        self.date_only = date_only
        self._min_val = None
        self._max_val = None

    @override
    def fit(self, values: Sequence[datetime.datetime | datetime.date], *, prepare_values: bool = True) -> None:
        if prepare_values:
            arr = np.array([_timestamp(v) for v in values]).reshape(-1, 1)
        else:
            arr = np.array(values).reshape(-1, 1)

        self.values = arr
        self._min_val = np.nanmin(arr)
        self._max_val = np.nanmax(arr)

    @override
    def encode_single(self, value: datetime.datetime | datetime.date) -> np.ndarray:
        if self._min_val is None or self._max_val is None:
            raise ValueError("Encoder not fitted yet")
        if self._min_val == self._max_val:
            # if the min and max values are the same, we can't normalize the value, so we return 0.0
            return np.array([[0.0]])

        timestamp = _timestamp(value)
        encoded = (timestamp - self._min_val) / (self._max_val - self._min_val)
        return np.array([[encoded]])

    @override
    def encode_batch(self, values: Iterable[datetime.datetime | datetime.date]) -> np.ndarray:
        if self._min_val is None or self._max_val is None:
            raise ValueError("Encoder not fitted yet")

        # values may be given as a flat sequence or as a column vector of shape (n, 1)
        flat_values = np.asarray(values, dtype="object").reshape(-1)
        arr = np.array([_timestamp(v) for v in flat_values]).reshape(-1, 1)
        if self._min_val == self._max_val:
            # if the min and max values are the same, we can't normalize the value, so we return 0.0
            return np.zeros_like(arr)

        encoded = (arr - self._min_val) / (self._max_val - self._min_val)
        return encoded

    @override
    def decode(self, vec: np.ndarray) -> datetime.datetime | datetime.date | None:
        if self._min_val is None or self._max_val is None:
            raise ValueError("Encoder not fitted yet")
        decoded = vec * (self._max_val - self._min_val) + self._min_val
        timestamp = decoded[0][0]
        if np.isnan(timestamp):
            return None
        dt = datetime.datetime.fromtimestamp(timestamp)  # noqa: DTZ006
        return dt.date() if self.date_only else dt


def cast_value(value: Any, *, datatype: str, null_placeholder: Any = None) -> Any:
    """Aligns values as written in SQL and as stored in a database.

    In SQL queries, values are typically written as strings and the database handles the conversion to the appropriate
    DB type. When data is loaded from the DB, the connector (e.g. pyscopg or duckdb) converts these DB values into a
    Python type. This creates a discrepancy: if we extract a filter value from a query, we cannot directly compare it
    against the filtered DB column, because the types do not match.

    `cast_value` solves this problem: it converts the SQL string into the same Python type that the connector would use
    to represent values of the given filter column's datatype.
    """

    if value is None:
        return null_placeholder

    datatype = datatype.lower()
    match datatype:
        case "integer" | "int" | "tinyint" | "smallint" | "bigint" | "hugeint" | "unsigned":
            if isinstance(value, (int, np.int_)):
                return value

            try:
                return int(value)
            except ValueError:
                return int(Decimal(str(value)))

        case "float" | "double" | "real" | "double precision":
            return float(value)

        case "varchar" | "text" | "character varying" | "char" | "character" | "string":
            return value

        case "timestamp" | "timestamp without time zone" | "timestamp with time zone":
            if isinstance(value, datetime.datetime):
                return value
            return datetime.datetime.fromisoformat(value)

        case "date" if isinstance(value, datetime.datetime):
            return value.date()
        case "date" if isinstance(value, datetime.date):
            return value
        case "date" if isinstance(value, str):
            # We need the datetime parser here because some systems allow "dates" like '1999-01-01 00:00:00'
            # However, this is not a valid date format according to ISO and the date parser cannot handle it.
            # On the other hand, '1999-01-01' is still a valid datetime format. In this case, the time portion is
            # set to 00:00:00, which is exactly what we want anyway.
            return datetime.datetime.fromisoformat(value).date()

        case "boolean" if isinstance(value, bool):
            return value
        case "boolean" if isinstance(value, str):
            return value.lower() == "true"

        case _ if datatype.startswith("varchar"):
            # DuckDB represents VARCHAR(42) as VARCHAR(42). Postgres only uses VARCHAR. We catch both cases with this
            # weird syntax.
            return value
        case _ if datatype.startswith("numeric"):
            # DuckDB represents NUMERIC(42, 2) as NUMERIC(42, 2). Postgres only uses NUMERIC.
            # We catch both cases with this weird syntax.
            # The common DB adapters (psycopg, duckdb) automatically parse NUMERIC as (Python) Decimal.
            # We follow their lead to ensure seemless integration with their result sets.
            if isinstance(value, Decimal):
                return value
            return Decimal(str(value))
        case _ if datatype.startswith("decimal"):
            # DuckDB represents DECIMAL(42, 2) as DECIMAL(42, 2). Postgres only uses DECIMAL.
            # We catch both cases with this weird syntax.
            if isinstance(value, Decimal):
                return value
            return Decimal(str(value))

        case _:
            raise TypeError(f"Cannot preprocess value {value}: Unknown type {datatype}")


def null_placeholder(dtype: str) -> Any:
    match dtype.lower():
        case "integer" | "int" | "bigint" | "smallint":
            return
