"""Miscellaneous utility functions that are of use for multiple optimizers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, override

import pandas as pd
import postbound as pb
import torch
from torch.utils.data import Dataset


def distinct_values_query(col: pb.ColumnReference) -> pb.SqlQuery:
    """Creates an SQL query to load all distinct values for a specific table.

    The values will be calculated in their natural ordering.
    """
    if (table := col.table) is None:
        raise ValueError("Column must be bound to a table")

    select_clause = pb.qal.Select.create_for(col, distinct=True)
    from_clause = pb.qal.From.create_for(table)
    orderby_clause = pb.qal.OrderBy.create_for(col)

    return pb.qal.as_query(select_clause, from_clause, orderby_clause)


def min_max_values_query(col: pb.ColumnReference) -> pb.SqlQuery:
    """Creates an SQL query to calculate the minimum and maximum value for a specific column."""
    if (table := col.table) is None:
        raise ValueError("Column must be bound to a table")

    min_col = pb.qal.FunctionExpression.create_min(col)
    max_col = pb.qal.FunctionExpression.create_max(col)
    select_clause = pb.qal.Select([pb.qal.Projection(min_col), pb.qal.Projection(max_col)])
    from_clause = pb.qal.From.create_for(table)

    return pb.qal.as_query(select_clause, from_clause)


def wrap_logger(logger: bool | pb.util.Logger) -> pb.util.Logger:
    """Creates a logger instance.

    If the argument already is a proper PostBOUND logger, it will not be modified.
    A boolean is interpreted as a flag to indicate whether logging is enabled or not.
    """
    if isinstance(logger, bool):
        return pb.util.standard_logger(logger)
    return logger


def load_training_samples(
    path: pd.DataFrame | Path | str,
    *,
    query_col: str = "query",
    verbose: bool | pb.util.Logger = False,
) -> pd.DataFrame:
    """Loads a Pandas DataFrame of training samples.

    The samples can be provided in different formats (e.g. CSV or Parquet). Queries will be parsed
    into proper PostBOUND query objects if necessary.

    Notes
    ------
    The main purpose of this method is to allow broad flexibility in how users can provide training
    samples (e.g., byspecifying the file path or by directly providing the actual data) while
    keeping the optimizers from implementing the same parsing logic over and over again.
    """
    samples = pb.util.read_df(path) if isinstance(path, (Path, str)) else path
    if isinstance(samples[query_col].iloc[0], pb.SqlQuery):
        # To support older Pandas versions that might not support dtype=str yet,
        # we perform an isinstance() check to determine if parsing is necessary.
        return samples

    log = wrap_logger(verbose)
    log("Parsing queries")
    samples[query_col] = samples[query_col].map(pb.parse_query)
    return samples


class PandasDataset(Dataset):
    """Wraps a Pandas DataFrame into a PyTorch Dataset.

    Each row in the DataFrame is interpreted as a single training sample. All columns are included.
    """

    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.df = dataframe

    def __len__(self) -> int:
        return len(self.df)

    @override
    def __getitem__(self, index: int):
        return list(self.df.iloc[index])


def resolve_torch_device(device: str | None = "") -> torch.device:
    """Resolves the device to use for PyTorch computations.

    If a device is given explicitly, it will be used. Otherwise, we check common backends for their availability and
    fall-back to CPU as a last resort.
    """
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.mps.is_available():
        return torch.device("mps")
    if torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _noop_parser[T](value: T) -> T:
    return value


def _int_parser(value: int | str) -> int | None:
    match value:
        case "null" | None:
            return None
        case int():
            return value
        case _:
            return int(value)


def _float_parser(value: float | str) -> float | None:
    match value:
        case "null" | None:
            return None
        case float():
            return value
        case _:
            return float(value)


def _timestamp_parser(ts: str) -> datetime | None:
    if ts == "null" or ts is None:
        return None
    return datetime.fromisoformat(ts)


def _date_parser(d: str) -> date | None:
    if d == "null" or d is None:
        return None
    return datetime.fromisoformat(d).date()


def _decimal_parser(d: str) -> Decimal | None:
    if d == "null" or d is None:
        return None
    return Decimal(d)


def _bool_parser(b: str) -> bool | None:
    if b == "null" or b is None:
        return None
    return b.lower() == "true" if isinstance(b, str) else bool(b)


def make_json_parser(column_dtype: str) -> Callable[[Any], Any]:
    """Creates a parser function to load the JSON-serialized values of a column.

    This functions as the inverse to PostBOUND's ``to_json()` utilitiy.
    """

    column_dtype = column_dtype.lower()
    match column_dtype:
        case "timestamp" | "timestamp with time zone" | "timestamp without time zone":
            return _timestamp_parser
        case "date":
            return _date_parser
        case "integer" | "bigint" | "smallint":
            return _int_parser
        case "float" | "double precision" | "real" | "double":
            return _float_parser
        case "varchar" | "character varying" | "text":
            return _noop_parser
        case "boolean":
            return _bool_parser

        # same weird logic as in cast_value(). See its comments for details
        case _ if column_dtype.startswith("varchar"):
            return _noop_parser
        case _ if column_dtype.startswith("decimal"):
            return _decimal_parser
        case _ if column_dtype.startswith("numeric"):
            return _decimal_parser

        case _:
            raise ValueError(f"Missing JSON parser for column type {column_dtype}")
