"""The factor graph of a join query (paper Sec. 3.1, Lemma 1), with binned factors (Sec. 4.1)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import override

import numpy as np
import postbound as pb

from ._base import SingleTableEstimator
from ._binning import Binning, KeyStatistics


@dataclass(frozen=True)
class JoinKeyVariable:
    """A variable of the factor graph: one join class of the query, i.e. a set of join keys that are equal.

    Variables are built from the query's join predicates (connected components of the equi-joins), not from the key
    groups of the schema. For example, ``ml.movie_id = t1.id AND ml.linked_movie_id = t2.id`` yields two variables,
    although all four keys belong to the same key group. Both variables use the bins of that key group.
    """

    columns: frozenset[pb.ColumnReference]
    """The (aliased) join keys of the class."""

    binning: Binning = field(compare=False, hash=False)
    """The bins shared by all keys of the class."""

    @property
    def n_bins(self) -> int:
        return self.binning.n_bins

    def column_of(self, table: pb.TableReference) -> pb.ColumnReference:
        """The key of `table` that belongs to this class."""
        candidates = [column for column in self.columns if column.table == table]
        if len(candidates) != 1:
            raise KeyError(f"Expected exactly one key of {table} in {self}, found {candidates}")
        return candidates[0]

    @override
    def __repr__(self) -> str:
        return "{" + " = ".join(sorted(str(column) for column in self.columns)) + "}"


@dataclass(frozen=True)
class Factor:
    """A factor of the graph: the estimated binned key distribution of a (filtered) table, or of several joined tables.

    Base factors represent a single table. Variable elimination produces factors (messages) that represent the join of
    all tables whose factors were combined, with the eliminated variables summed out.

    `counts` has one axis per variable, entry ``[b1, ..., bn]`` is the estimated number of rows whose keys fall into
    the bins ``b1, ..., bn`` (rows with a NULL key are not part of any bin). A factor without variables is a scalar,
    the size of a table that is not joined with any other table (i.e. a cross product).

    `mfvs` contains for every variable the MFV count of the table's key in each bin. The arrays are broadcastable to
    `counts`. Following the paper, base tables carry the 1-D MFVs of their keys, reshaped to have length 1 along all
    other axes.

    A table with more than two keys in the query is split into several 1-D factors (see `FactorGraph.from_query`).
    The split factors are scaled, their `counts` and `mfvs` are relative to the table size.
    """

    tables: frozenset[pb.TableReference]
    variables: tuple[JoinKeyVariable, ...]
    counts: np.ndarray
    mfvs: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        expected_shape = tuple(variable.n_bins for variable in self.variables)
        if self.counts.shape != expected_shape:
            raise ValueError(f"Factor of {self._label()} has shape {self.counts.shape}, expected {expected_shape}")
        if len(self.mfvs) != len(self.variables):
            raise ValueError(f"Factor of {self._label()} needs one MFV array per variable")
        for mfv in self.mfvs:
            np.broadcast_shapes(mfv.shape, self.counts.shape)  # raises if incompatible

    def mfv_of(self, variable: JoinKeyVariable) -> np.ndarray:
        """The MFV counts of a variable, broadcast to the shape of `counts`."""
        return np.broadcast_to(self.mfvs[self.variables.index(variable)], self.counts.shape)

    def _label(self) -> str:
        return " ⋈ ".join(sorted(table.identifier() for table in self.tables))

    @override
    def __repr__(self) -> str:
        return f"Factor({self._label()}: {', '.join(map(repr, self.variables))})"


class FactorGraph:
    """The factor graph of a join query: one variable per join class, one factor per table (Lemma 1).

    The partition function of the graph is the cardinality of the query. FactorJoin replaces the sums over the
    variables' values by sums over their bins and bounds each bin by the MFV counts (eq. 5).

    Use `from_query` to build the graph for a query, and `upper_bound` to estimate its cardinality.

    Parameters
    ----------
    variables : Iterable[JoinKeyVariable]
        The variables, i.e. the join classes of the query.
    factors : Iterable[Factor]
        The factors of the tables. They may only reference the given variables.
    """

    @staticmethod
    def from_query(
        query: pb.SqlQuery,
        *,
        estimators: Mapping[pb.TableReference, SingleTableEstimator],
        statistics: KeyStatistics,
    ) -> FactorGraph:
        """Builds the factor graph of a query.

        Each table obtains its binned key distribution from its single-table estimator, conditioned on the table's
        filters. The dimensionality of the factors follows the scope decisions:

        - a table with one key in the query has a 1-D factor,
        - a table with two keys has a 2-D factor (joint distribution, but the 1-D MFVs of each key),
        - a table with more keys is split into 1-D factors that assume independence between the keys (the reference
          only supports up to two keys per table in its BayesCard path and uses 1-D factors only in its sampling
          path). The joint is approximated as ``|Q(T)| * prod_i P(key_i)``, i.e. the first factor holds the absolute
          counts of its key, all others hold their counts relative to the filtered table size ``|Q(T)|``. Their MFVs
          are scaled by the same factor, so that the per-bin bounds scale consistently.

        Parameters
        ----------
        query : pb.SqlQuery
            The (sub-)query to estimate. Only inner equi-joins between columns are supported.
        estimators : Mapping[pb.TableReference, SingleTableEstimator]
            The single-table estimator of every (non-aliased) table of the query.
        statistics : KeyStatistics
            Binning and MFVs of the join keys.
        """
        joins = query.joins()
        if not pb.qal.all_binary_predicates(joins):
            raise ValueError(f"FactorJoin only supports equi-joins, not {joins}")

        variables = [
            _make_variable(join_class, statistics=statistics)
            for join_class in pb.transform.determine_join_equivalence_classes(joins)
        ]
        variables.sort(key=repr)  # deterministic order, independent of the predicate order of the query

        factors: list[Factor] = []
        for table in sorted(query.tables(), key=lambda tab: tab.identifier()):
            estimator = estimators.get(table.drop_alias())
            if estimator is None:
                raise KeyError(f"No single-table estimator for table {table.drop_alias()}")
            table_variables = [variable for variable in variables if any(c.table == table for c in variable.columns)]
            factors.extend(
                _make_factors(
                    table,
                    table_variables,
                    filters=query.filters_for(table),
                    estimator=estimator,
                    statistics=statistics,
                )
            )

        return FactorGraph(variables, factors)

    def __init__(self, variables: Iterable[JoinKeyVariable], factors: Iterable[Factor]) -> None:
        self._variables = tuple(variables)
        self._factors = tuple(factors)
        unknown = {variable for factor in self._factors for variable in factor.variables} - set(self._variables)
        if unknown:
            raise ValueError(f"Factors reference unknown variables: {unknown}")

    @property
    def variables(self) -> Sequence[JoinKeyVariable]:
        return self._variables

    @property
    def factors(self) -> Sequence[Factor]:
        return self._factors

    def factors_of(self, variable: JoinKeyVariable) -> list[Factor]:
        """All factors that are connected to a variable."""
        return [factor for factor in self._factors if variable in factor.variables]

    def elimination_order(self) -> list[JoinKeyVariable]:
        """Determines the order in which `upper_bound` sums out the variables.

        The paper does not specify the order ("the VE algorithm generates an optimal elimination order"). We use the
        static heuristic of the reference (``Bound_ensemble.get_optimal_elimination_order``, ``bound.py:210``): for
        every variable, consider the number of join keys of each of its tables in the query. Variables are ordered by

        1. the maximum of these numbers (smaller first),
        2. the number of tables that attain this maximum (fewer first),
        3. the number of keys of the variable (fewer first).

        The heuristic eliminates the "leaves" of the join graph first, so that the intermediate messages stay small.
        We reproduce the selection sort of the reference exactly, including a quirk: the tie-breakers 2. and 3. are
        also applied if the candidate's maximum is *larger* than the current minimum's (the ``else`` branch of
        ``bound.py:235-247``), so a variable can be chosen although its maximum is larger. The initial order (the
        tie-breaker of last resort) is the order of `variables`, whereas the reference uses the order in which it parsed
        the join predicates.
        """
        keys_per_table: dict[pb.TableReference, int] = {}
        for variable in self._variables:
            for column in variable.columns:
                if column.table is not None:
                    keys_per_table[column.table] = keys_per_table.get(column.table, 0) + 1

        def key_counts(variable: JoinKeyVariable) -> list[int]:
            return [keys_per_table[column.table] for column in variable.columns if column.table is not None]

        def n_max(variable: JoinKeyVariable) -> int:
            counts = key_counts(variable)
            return counts.count(max(counts))

        order = list(self._variables)
        for i in range(len(order)):
            min_idx = i
            for j in range(i + 1, len(order)):
                current_min, candidate = order[min_idx], order[j]
                if (
                    max(key_counts(candidate)) < max(key_counts(current_min))
                    or n_max(candidate) < n_max(current_min)
                    or len(candidate.columns) < len(current_min.columns)
                ):
                    min_idx = j
            order[i], order[min_idx] = order[min_idx], order[i]
        return order

    def upper_bound(self, *, order: Sequence[JoinKeyVariable] | None = None) -> float:
        """Computes FactorJoin's probabilistic upper bound on the query's cardinality by variable elimination.

        Each step sums out one variable (see `eliminate_variable`). Once all variables are eliminated, only scalar
        factors remain (one per connected component of the join graph), whose product is the bound.

        Parameters
        ----------
        order : Sequence[JoinKeyVariable] | None, optional
            The elimination order. Defaults to `elimination_order`.
        """
        order = self.elimination_order() if order is None else list(order)
        if set(order) != set(self._variables) or len(order) != len(self._variables):
            raise ValueError("The elimination order must contain every variable exactly once")

        factors = list(self._factors)
        for variable in order:
            connected = [factor for factor in factors if variable in factor.variables]
            factors = [factor for factor in factors if variable not in factor.variables]
            factors.append(eliminate_variable(variable, connected))

        bound = 1.0
        for factor in factors:
            bound *= float(factor.counts)
        return bound

    @override
    def __repr__(self) -> str:
        return f"FactorGraph(variables={list(self._variables)}, factors={list(self._factors)})"


_MAX_JOINT_CELLS = 50_000_000
"""Safety limit for the number of cells that a single elimination step may materialize (400 MB of float64)."""


def eliminate_variable(variable: JoinKeyVariable, factors: Sequence[Factor]) -> Factor:
    """Sums out a variable from the product of its factors, bounding each bin by the generalized eq. 5.

    Let ``f_1, ..., f_n`` be the factors connected to the variable, ``c_i`` their counts and ``V*_i`` the MFV counts
    of their keys of the variable. All factors are aligned in the joint space of the variable and all other variables
    of the factors. For every bin of the variable (and every cell of the other variables), the bound is

        prod_i m_i * min_i(c_i / m_i),    with m_i = min(V*_i, c_i).

    This is eq. 5 generalized to n keys, as the paper describes for VE (Sec. 4.1, "its probabilistic bound can be
    derived using Equation 5 over multiple equivalent join keys"). Capping the MFV at the count (an MFV can never
    exceed the total count) follows the reference (``compute_bound_oned``, ``bound.py:193``). Cells where any capped
    MFV is 0 contribute 0. Summing over the variable's bins yields the counts of the resulting factor.

    The resulting factor also needs MFV counts for its remaining variables, so that later steps can bound them. A row
    of the result with value ``w`` for a remaining variable ``u`` combines at most ``V*_f(u)[w]`` rows of each factor
    ``f`` that contains ``u`` with at most ``max_b V*_g(variable)[b]`` rows of each factor ``g`` that does not. The
    paper multiplies "the corresponding MFV counts" (Sec. 5.2, eq. 17 of the technical report), but the bin of the
    eliminated variable is undefined once it is summed out. We take its maximum MFV, which keeps the bound sound
    (decided 2026-12-04). The reference keeps the MFVs of the remaining keys unchanged instead.

    Parameters
    ----------
    variable : JoinKeyVariable
        The variable to sum out.
    factors : Sequence[Factor]
        All factors that are connected to the variable.

    Returns
    -------
    Factor
        The factor of the joined tables over all remaining variables of `factors`.
    """
    if not factors:
        raise ValueError(f"Variable {variable} is not connected to any factor")
    remaining = sorted({other for factor in factors for other in factor.variables if other != variable}, key=repr)
    joint = [variable, *remaining]
    joint_shape = tuple(var.n_bins for var in joint)
    if int(np.prod(joint_shape, dtype=np.float64)) > _MAX_JOINT_CELLS:
        raise ValueError(f"Eliminating {variable} requires a joint space of shape {joint_shape}, which is too large")

    bound_product: np.ndarray | float = 1.0
    min_ratio: np.ndarray | None = None
    for factor in factors:
        counts = _align(factor.counts, factor.variables, joint)
        mfvs = np.minimum(_align(factor.mfv_of(variable), factor.variables, joint), counts)
        ratio = np.divide(counts, mfvs, out=np.zeros(np.broadcast_shapes(counts.shape, mfvs.shape)), where=mfvs > 0)
        bound_product = bound_product * mfvs
        min_ratio = ratio if min_ratio is None else np.minimum(min_ratio, ratio)
    assert min_ratio is not None
    per_bin = np.broadcast_to(bound_product * min_ratio, joint_shape)
    message_counts = per_bin.sum(axis=0)

    message_mfvs: list[np.ndarray] = []
    for other in remaining:
        mfv: np.ndarray | float = 1.0
        for factor in factors:
            key = other if other in factor.variables else variable
            # maximum over the bins of the eliminated variable: either the remaining key's MFV does not depend on it
            # (base factors), or it does (messages) and we need a bound that holds for all of its bins
            term = _align(factor.mfv_of(key), factor.variables, joint).max(axis=0, keepdims=True)
            mfv = mfv * term
        message_mfvs.append(np.asarray(mfv)[0])  # drop the (length-1) axis of the eliminated variable

    tables = frozenset().union(*(factor.tables for factor in factors))
    return Factor(tables, tuple(remaining), message_counts, tuple(message_mfvs))


def _align(array: np.ndarray, variables: Sequence[JoinKeyVariable], joint: Sequence[JoinKeyVariable]) -> np.ndarray:
    """Transposes an array over `variables` into the axis order of `joint`, with length-1 axes for missing variables."""
    array = np.asarray(array)
    axes = [variables.index(var) for var in joint if var in variables]
    aligned = np.transpose(array, axes) if axes else array
    shape = [var.n_bins if var in variables else 1 for var in joint]
    return aligned.reshape(shape)


def _make_variable(join_class: frozenset[pb.ColumnReference], *, statistics: KeyStatistics) -> JoinKeyVariable:
    """Creates the variable of a join class, using the binning that all of its keys share.

    Raises a `ValueError` if the keys are not binned, belong to different key groups, or contain two keys of the same
    table: the binned factors cannot represent such joins.
    """
    binnings = {column: statistics.binning_of(column) for column in join_class}
    unbinned = [column for column, binning in binnings.items() if binning is None]
    if unbinned:
        raise ValueError(f"Join keys {unbinned} are not part of any key group of the schema")
    distinct = {id(binning): binning for binning in binnings.values() if binning is not None}
    if len(distinct) != 1:
        # e.g. a join between keys of different key groups: there are no shared bins to sum over
        raise ValueError(f"Join keys {sorted(map(str, join_class))} do not share the same binning")

    tables = [column.table for column in join_class]
    if len(tables) != len(set(tables)):
        # e.g. a.x = b.y AND a.z = b.y would require P(a.x = v, a.z = v), which the binned distributions cannot answer
        raise ValueError(f"Join class {sorted(map(str, join_class))} contains multiple keys of the same table")
    return JoinKeyVariable(join_class, next(iter(distinct.values())))


def _make_factors(
    table: pb.TableReference,
    variables: Sequence[JoinKeyVariable],
    *,
    filters: pb.qal.AbstractPredicate | None,
    estimator: SingleTableEstimator,
    statistics: KeyStatistics,
) -> list[Factor]:
    """Creates the factor(s) of one table in the query, see `FactorGraph.from_query` for the dimensionality rules."""
    keys = [variable.column_of(table) for variable in variables]

    if not variables:
        total = float(estimator.total_cardinality(filters))
        return [Factor(frozenset([table]), (), np.asarray(total), ())]

    if len(variables) <= 2:
        counts = np.asarray(estimator.key_distribution(filters, keys=keys), dtype=np.float64)
        # The paper keeps one MFV array per join key (Sec. 4.1: "MFV counts V* for all bins of each join-key"), even
        # for 2-D factors. The reference's VE path uses cell-wise 2-D MFVs instead (decided 2026-12-04: paper).
        mfvs = [statistics.mfvs(key).astype(np.float64) for key in keys]
        if len(variables) == 1:
            return [Factor(frozenset([table]), tuple(variables), counts, (mfvs[0],))]
        return [Factor(frozenset([table]), tuple(variables), counts, (mfvs[0][:, np.newaxis], mfvs[1][np.newaxis, :]))]

    # More than two keys: independence between the keys, |Q(T)| * prod_i P(key_i)
    total = float(estimator.total_cardinality(filters))
    factors: list[Factor] = []
    for i, (variable, key) in enumerate(zip(variables, keys)):
        counts = np.asarray(estimator.key_distribution(filters, keys=[key]), dtype=np.float64)
        mfvs = statistics.mfvs(key).astype(np.float64)
        if i > 0:
            scale = 1.0 / total if total > 0 else 0.0
            counts, mfvs = counts * scale, mfvs * scale
        factors.append(Factor(frozenset([table]), (variable,), counts, (mfvs,)))
    return factors
