"""Evidence weights: how much of each discretization code satisfies a filter predicate.

Discretizers (`_discretize.py`) only map values to codes. The weight providers in this module translate column
constraints into per-code weights for the Bayes network, following the reference implementation:

- `FrequencyWeights` (categorical and boolean columns, pre-built schemes): enumerate the qualifying values, each value
  contributes its share of its code's rows (reference: ``n_in_bin``). MCVs and boolean values are alone in their code
  and therefore contribute 1.
- `CoverageWeights` (continuous columns): every constraint becomes a closed range and each bin contributes the
  fraction of its interval that is covered by the range (reference: ``continuous_range_map``).
"""

from __future__ import annotations

import bisect
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any, Protocol

import numpy as np
import postbound as pb

from ..util import make_json_parser
from ._core import BayesCardSpec
from ._discretize import ColumnDiscretizer, ContinuousDiscretizer, ValueParser, fetch_value_frequencies


class UnsupportedConstraintError(ValueError):
    """Raised by a discretizer if a constraint cannot be expressed in the BayesCard model of its column."""


@dataclass(frozen=True)
class ColumnConstraint:
    """The conjunction of all simple filters on a single column.

    This mirrors the per-attribute query format of the reference implementation, which is either a list of allowed
    values (from ``=``, ``IN`` and, for categorical columns, comparisons enumerated over the domain) or a closed range
    (continuous columns).

    All values must already have the Python type of the column's values (see `cast_value`); the constraint compares
    them as they are.

    Attributes
    ----------
    values : frozenset | None
        The allowed values (``=`` or ``IN``). ``None`` if there is no such restriction.
    lower, upper : Any
        The range bounds. ``None`` if unbounded.
    lower_inclusive, upper_inclusive : bool
        Whether the respective bound is part of the range.
    is_null : bool | None
        ``True`` for *IS NULL*, ``False`` for *IS NOT NULL*, ``None`` if NULLs are not constrained explicitly.
    excluded : frozenset
        Values that must not occur (``<>`` or ``NOT IN``). Like every other value restriction, this also excludes
        NULLs, because ``NULL NOT IN (...)`` is never true. The reference supports neither operator.
    """

    values: frozenset | None = None
    lower: Any = None
    lower_inclusive: bool = True
    upper: Any = None
    upper_inclusive: bool = True
    is_null: bool | None = None
    excluded: frozenset = frozenset()

    @staticmethod
    def equal(*values: Any) -> ColumnConstraint:
        return ColumnConstraint(values=frozenset(values))

    @staticmethod
    def not_equal(*values: Any) -> ColumnConstraint:
        return ColumnConstraint(excluded=frozenset(values))

    @property
    def restricts_values(self) -> bool:
        """Whether the constraint restricts the non-NULL values (in which case NULLs never qualify)."""
        return self.values is not None or self.lower is not None or self.upper is not None or bool(self.excluded)

    def intersect(self, other: ColumnConstraint) -> ColumnConstraint:
        values = self.values if other.values is None else other.values
        if self.values is not None and other.values is not None:
            values = self.values & other.values

        lower, lower_incl = _tighter_bound(
            (self.lower, self.lower_inclusive), (other.lower, other.lower_inclusive), pick_max=True
        )
        upper, upper_incl = _tighter_bound(
            (self.upper, self.upper_inclusive), (other.upper, other.upper_inclusive), pick_max=False
        )

        is_null = self.is_null if other.is_null is None else other.is_null
        if self.is_null is not None and other.is_null is not None and self.is_null != other.is_null:
            # IS NULL AND IS NOT NULL: nothing qualifies. An empty value set expresses exactly that.
            return ColumnConstraint(values=frozenset())

        return replace(
            self,
            values=values,
            lower=lower,
            lower_inclusive=lower_incl,
            upper=upper,
            upper_inclusive=upper_incl,
            is_null=is_null,
            excluded=self.excluded | other.excluded,
        )

    def matches(self, value: Any) -> bool:
        """Checks whether a non-NULL value satisfies the value and range restrictions."""
        if self.values is not None and value not in self.values:
            return False
        if value in self.excluded:
            return False
        if self.lower is not None and (value < self.lower or (value == self.lower and not self.lower_inclusive)):
            return False
        return self.upper is None or not (value > self.upper or (value == self.upper and not self.upper_inclusive))


def _tighter_bound(a: tuple[Any, bool], b: tuple[Any, bool], *, pick_max: bool) -> tuple[Any, bool]:
    if a[0] is None:
        return b
    if b[0] is None:
        return a
    if a[0] == b[0]:
        return a[0], a[1] and b[1]
    tighter = (a[0] > b[0]) == pick_max
    return a if tighter else b


def _as_number(value: Any) -> float:
    """Maps continuous values to floats for the fractional bin coverage. Dates use days, timestamps seconds."""
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, date):
        return float(value.toordinal())
    try:
        return float(value)
    except (TypeError, ValueError) as e:
        raise UnsupportedConstraintError(f"Cannot compute bin coverage for non-numeric value {value!r}") from e


class ColumnWeights(Protocol):
    """Translates constraints on a single column into per-code weights for the column's discretizer."""

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the weight vectors. Always matches the shape of the discretizer."""
        ...

    @property
    def null_code(self) -> int:
        """The code of NULL values. Always matches the NULL code of the discretizer."""
        ...

    def match_weights(self, constraint: ColumnConstraint) -> np.ndarray:
        """Computes, for each code, the fraction of its (non-NULL) rows that satisfy the constraint's value and range
        restrictions.

        The NULL code is handled by `constraint_weights` and can be left at an arbitrary value. Raises
        `UnsupportedConstraintError` if the constraint cannot be represented for this column.
        """
        ...

    def __json__(self) -> pb.util.jsondict:
        """Serializes the weights. The result must contain a ``"type"`` key with a registered loader."""
        ...


type WeightsLoader = Callable[[dict, ColumnDiscretizer, BayesCardSpec, ValueParser], ColumnWeights]
_WEIGHTS_LOADERS: dict[str, WeightsLoader] = {}


def register_weights_loader(kind: str, loader: WeightsLoader) -> None:
    """Makes custom evidence weights loadable via `load_weights_json`.

    The `loader` receives the JSON data of the weights, the (already loaded) discretizer of the column, the spec of the
    BayesCard model and a parser that restores the column's values from their JSON representation.
    """
    _WEIGHTS_LOADERS[kind] = loader


def load_weights_json(
    json_data: dict | str,
    *,
    column: pb.ColumnReference,
    discretizer: ColumnDiscretizer,
    spec: BayesCardSpec,
    database: pb.Database,
) -> ColumnWeights:
    """Re-creates evidence weights from their JSON representation (see the ``__json__`` methods).

    The weights are bound to the (already loaded) `discretizer` of the column. The database is required to determine
    the column's data type, which is used to parse the stored values.
    """
    if isinstance(json_data, str):
        json_data = json.loads(json_data)
    kind = json_data["type"]
    loader = _WEIGHTS_LOADERS.get(kind)
    if loader is None:
        raise ValueError(f"No loader registered for weights type '{kind}' (column {column})")
    parser = make_json_parser(database.schema().datatype(column))
    return loader(json_data, discretizer, spec, parser)


def constraint_weights(weights: ColumnWeights, constraint: ColumnConstraint) -> np.ndarray:
    """Translates a column constraint into the evidence vector for the Bayes network."""
    if constraint.is_null:
        evidence = np.zeros(weights.shape, dtype=float)
        if not constraint.restricts_values:
            evidence[weights.null_code] = 1.0
        return evidence

    if constraint.restricts_values:
        evidence = np.asarray(weights.match_weights(constraint), dtype=float).copy()
    else:
        evidence = np.ones(weights.shape, dtype=float)
    if constraint.restricts_values or constraint.is_null is False:
        evidence[weights.null_code] = 0.0
    return evidence


class FrequencyWeights[T]:
    """Weights based on the exact frequency of every distinct value.

    Each value contributes ``freq(value) / freq(code)`` to its code, where `freq(code)` is the total frequency of all
    values that the discretizer maps to the same code. This reproduces the reference's ``n_in_bin`` for categorical
    columns, is 1 for MCVs and boolean values, and works for arbitrary value-to-code mappings (e.g. FactorJoin's
    buckets). Values that do not occur in the column contribute nothing.
    """

    @staticmethod
    def create_online(
        column: pb.ColumnReference, *, discretizer: ColumnDiscretizer[T], database: pb.Database
    ) -> FrequencyWeights[T]:
        result_set = fetch_value_frequencies(column, database=database, exclude_nulls=True)
        return FrequencyWeights(
            discretizer,
            values=[value for value, _ in result_set],
            frequencies=[freq for _, freq in result_set],
        )

    def __init__(
        self, discretizer: ColumnDiscretizer[T], *, values: Sequence[T | None], frequencies: Sequence[int]
    ) -> None:
        if len(values) != len(frequencies):
            raise ValueError("Values and frequencies must be aligned")
        self._shape = discretizer.shape
        self._null_code = discretizer.null_code

        # Values are kept in Python sort order so that range constraints can be answered by bisection.
        non_null = [(value, freq) for value, freq in zip(values, frequencies) if value is not None]
        non_null.sort(key=lambda pair: pair[0])
        self._values: list[T] = [value for value, _ in non_null]
        self._frequencies: list[int] = [freq for _, freq in non_null]
        freqs = np.array(self._frequencies, dtype=float)

        self._codes = discretizer.discretize_batch(self._values) if self._values else np.zeros(0, dtype=int)
        code_totals = np.bincount(self._codes, weights=freqs, minlength=self._shape[0])
        self._fractions = freqs / code_totals[self._codes] if len(freqs) else freqs
        self._index = {value: idx for idx, value in enumerate(self._values)}

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def null_code(self) -> int:
        return self._null_code

    def match_weights(self, constraint: ColumnConstraint) -> np.ndarray:
        # Reference (query_decoding + realign): enumerate the qualifying domain values and sum their share per code.
        # The reference caps the per-code sum at 1, which only guards against floating point noise here.
        weights = np.zeros(self._shape, dtype=float)
        if not self._values:
            return weights

        if constraint.values is not None:
            candidates = [self._index[value] for value in constraint.values if value in self._index]
            candidates = [idx for idx in candidates if constraint.matches(self._values[idx])]
        else:
            lo, hi = 0, len(self._values)
            if constraint.lower is not None:
                bisect_lower = bisect.bisect_left if constraint.lower_inclusive else bisect.bisect_right
                lo = bisect_lower(self._values, constraint.lower)  # type: ignore
            if constraint.upper is not None:
                bisect_upper = bisect.bisect_right if constraint.upper_inclusive else bisect.bisect_left
                hi = bisect_upper(self._values, constraint.upper)  # type: ignore
            hi = max(lo, hi)
            candidates = range(lo, hi)

            if constraint.excluded:
                # The range is contiguous, so excluded values are subtracted afterwards instead of filtering the
                # (potentially huge) candidate range. Values are excluded only if they fall into the range.
                removed = [self._index[value] for value in constraint.excluded if value in self._index]
                removed = [idx for idx in removed if lo <= idx < hi]
                if removed:
                    idx = np.asarray(removed, dtype=int)
                    np.subtract.at(weights, self._codes[idx], self._fractions[idx])

        if candidates:
            idx = np.asarray(candidates, dtype=int)
            np.add.at(weights, self._codes[idx], self._fractions[idx])
        return np.clip(weights, 0.0, 1.0)

    def __json__(self) -> pb.util.jsondict:
        return {
            "type": "frequency",
            "values": [value.item() if isinstance(value, np.generic) else value for value in self._values],
            "frequencies": [int(freq) for freq in self._frequencies],
        }

    @staticmethod
    def _load_json(
        json_data: dict, discretizer: ColumnDiscretizer, spec: BayesCardSpec, parser: ValueParser
    ) -> FrequencyWeights:
        values = [parser(value) for value in json_data["values"]]
        return FrequencyWeights(discretizer, values=values, frequencies=json_data["frequencies"])


class CoverageWeights[T]:
    """Weights based on the fraction of each bin's interval that is covered by a range (continuous columns).

    Follows the reference (``construct_table_query``, ``query_decoding``, ``continuous_range_map``): every constraint
    becomes a closed range [l, r]. Strict bounds are shifted by `spec.continuous_strict_epsilon` (reference: 1e-6) and
    equality is [v - w, v + w] with ``w = spec.continuous_equality_width`` (reference: 0.5). Beyond the reference,
    ``IN`` covers the union of the equality windows of its values (the reference rejects IN on continuous columns),
    and ``<>`` / ``NOT IN`` remove the equality windows of their values from the covered region.

    The interval of each code is derived from the discretizer's edges: code 0 is the singleton bin [min, min], code
    i > 0 is the interval (edges[i-1], edges[i]]. The overflow code never receives any weight.
    """

    def __init__(self, discretizer: ContinuousDiscretizer[T], *, spec: BayesCardSpec) -> None:
        self._equality_width = spec.continuous_equality_width
        self._strict_epsilon = spec.continuous_strict_epsilon
        self._shape = discretizer.shape
        self._null_code = discretizer.null_code
        self._edges = np.array([_as_number(edge) for edge in discretizer.edges], dtype=float)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def null_code(self) -> int:
        return self._null_code

    def match_weights(self, constraint: ColumnConstraint) -> np.ndarray:
        weights = np.zeros(self._shape, dtype=float)
        if len(self._edges) == 0:
            return weights

        left, right = -np.inf, np.inf
        if constraint.lower is not None:
            lower = _as_number(constraint.lower) + (0.0 if constraint.lower_inclusive else self._strict_epsilon)
            left = max(left, lower)
        if constraint.upper is not None:
            upper = _as_number(constraint.upper) - (0.0 if constraint.upper_inclusive else self._strict_epsilon)
            right = min(right, upper)

        # The covered region is a set of disjoint intervals: the range itself, or the (merged) equality windows of
        # the = / IN values within the range.
        if constraint.values is None:
            covered = [(left, right)]
        else:
            covered = [(max(lo, left), min(hi, right)) for lo, hi in self._equality_windows(constraint.values)]
        covered = [(lo, hi) for lo, hi in covered if lo <= hi]
        excluded = self._equality_windows(constraint.excluded)

        coverage = np.zeros(len(self._edges), dtype=float)
        for covered_left, covered_right in covered:
            coverage += self._coverage(covered_left, covered_right)
            for excluded_left, excluded_right in excluded:
                # <> v and NOT IN remove the equality windows [v - w, v + w] of their values from the region.
                lo, hi = max(covered_left, excluded_left), min(covered_right, excluded_right)
                if lo <= hi:
                    coverage -= self._coverage(lo, hi)

        weights[: len(self._edges)] = coverage
        return np.clip(weights, 0.0, 1.0)

    def _coverage(self, left: float, right: float) -> np.ndarray:
        """The fraction of each bin's interval (code 0 to the last edge) that lies within [left, right]."""
        edges = self._edges
        coverage = np.empty(len(edges), dtype=float)
        coverage[0] = float(left <= edges[0] <= right)
        lo, hi = edges[:-1], edges[1:]
        overlap = np.clip(np.minimum(right, hi) - np.maximum(left, lo), 0.0, None)
        coverage[1:] = overlap / (hi - lo)
        return coverage

    def _equality_windows(self, values: frozenset) -> list[tuple[float, float]]:
        """The equality windows [v - w, v + w] of the values, sorted and with overlapping windows merged.

        Merging ensures that no part of a bin is counted (or removed) twice. For excluded values, the windows are
        open intervals in SQL terms, but the coverage model does not distinguish between open and closed bounds (except
        for the singleton bin of code 0, where an excluded minimum is removed as well).
        """
        windows = sorted(
            (point - self._equality_width, point + self._equality_width)
            for point in (_as_number(value) for value in values)
        )
        merged: list[tuple[float, float]] = []
        for window_left, window_right in windows:
            if merged and window_left < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], window_right))
            else:
                merged.append((window_left, window_right))
        return merged

    def __json__(self) -> pb.util.jsondict:
        # Everything is derived from the discretizer's edges and the spec, which are both stored separately.
        return {"type": "coverage"}

    @staticmethod
    def _load_json(
        json_data: dict, discretizer: ColumnDiscretizer, spec: BayesCardSpec, parser: ValueParser
    ) -> CoverageWeights:
        if not isinstance(discretizer, ContinuousDiscretizer):
            raise TypeError(f"Coverage weights require a continuous discretizer, not {type(discretizer).__name__}")
        return CoverageWeights(discretizer, spec=spec)


register_weights_loader("frequency", FrequencyWeights._load_json)
register_weights_loader("coverage", CoverageWeights._load_json)
