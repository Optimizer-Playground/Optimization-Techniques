from __future__ import annotations

import itertools
import json
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

import networkx as nx
import numpy as np
import postbound as pb
import sklearn.metrics

from ..preprocessing import cast_value
from ..util import wrap_logger
from ._core import BayesCardSchema, BayesCardSpec
from ._discretize import (
    BooleanDiscretizer,
    CategoricalDiscretizer,
    ColumnDiscretizer,
    ContinuousDiscretizer,
    detect_target_type,
    fetch_value_frequencies,
    load_discretizer_json,
)
from ._weights import (
    ColumnConstraint,
    ColumnWeights,
    CoverageWeights,
    FrequencyWeights,
    UnsupportedConstraintError,
    constraint_weights,
    load_weights_json,
)

type Evidence = Mapping[pb.ColumnReference, np.ndarray]
"""Per-column weight vectors over the column's codes.

``evidence[col][code]`` is the fraction of the rows in `code` that satisfy the predicates on `col`: 0/1 for MCV codes,
NULL and boolean codes, and fractional for (partially covered) bins. Columns without predicates are left out.
"""

_MAX_EINSUM_INDICES = 52  # numpy's einsum supports at most 52 distinct subscripts


@dataclass(frozen=True)
class BayesNode:
    """A single random variable of the network.

    Attributes
    ----------
    column : pb.ColumnReference
        The column that this node models.
    discretizer : ColumnDiscretizer
        Maps column values to the codes 0, ..., k-1 of this node.
    weights : ColumnWeights
        Translates filter predicates on the column into evidence over the node's codes. The network itself does not
        use the weights, they are kept here so that a node remains a single unit.
    parents : tuple[pb.ColumnReference, ...]
        The parent columns. Empty for the root. Chow-Liu trees have at most one parent, but nothing below depends on
        that.
    cpt : np.ndarray
        The conditional probability table P(column | parents) with shape ``(*parent_cards, k)``, i.e. one axis per
        parent (in the order of `parents`) and the last axis for this node. Every slice along the last axis must sum
        to 1, including parent configurations that never occurred during training (uniform, like pgmpy's MLE).
    datatype : str
        The column's data type in the database schema. Filter literals are cast to this type before they are
        translated into evidence (see `Predicate2EvidenceWalker`). It is not persisted, but re-read from the database
        schema whenever the network is loaded.
    """

    column: pb.ColumnReference
    discretizer: ColumnDiscretizer
    weights: ColumnWeights
    parents: tuple[pb.ColumnReference, ...]
    cpt: np.ndarray
    datatype: str

    @property
    def cardinality(self) -> int:
        return self.cpt.shape[-1]

    def __json__(self) -> pb.util.jsondict:
        return {
            "column": self.column,
            "parents": list(self.parents),
            "discretizer": self.discretizer,
            "weights": self.weights,
            "cpt": {"shape": list(self.cpt.shape), "values": self.cpt.ravel().tolist()},
        }


class BayesNetwork:
    """A Bayes network over (a subset of) the columns of a single table.

    The network represents the joint distribution P(X_1, ..., X_n) = prod_i P(X_i | parents(X_i)) over the discretized
    columns and answers queries of the form |T| * P(evidence, out_1 = o_1, ..., out_m = o_m). For plain BayesCard,
    `out` is empty and the result is the cardinality estimate. For FactorJoin, `out` are the join keys and the result
    is the (bucketized) key distribution of the filtered table.
    """

    def __init__(
        self,
        *,
        table: pb.TableReference,
        n_rows: pb.Cardinality | float,
        nodes: Iterable[BayesNode],
        key_columns: Sequence[pb.ColumnReference] = (),
    ) -> None:
        self._table = table
        self._n_rows = float(n_rows)
        self._nodes = _topological_order(nodes)
        self._key_columns = tuple(key_columns)

        for column, node in self._nodes.items():
            if column.table != table:
                raise ValueError(f"Node {column} does not belong to table {table}")
            expected_shape = (*(self._nodes[parent].cardinality for parent in node.parents), *node.discretizer.shape)
            if node.cpt.shape != expected_shape:
                raise ValueError(f"CPT of {column} has shape {node.cpt.shape}, expected {expected_shape}")
            if node.weights.shape != node.discretizer.shape or node.weights.null_code != node.discretizer.null_code:
                raise ValueError(f"Weights of {column} do not match its discretizer")
            if not np.allclose(node.cpt.sum(axis=-1), 1.0):
                raise ValueError(f"CPT of {column} is not normalized")
        unknown_keys = [key for key in self._key_columns if key not in self._nodes]
        if unknown_keys:
            raise ValueError(f"Key columns are not part of the network: {unknown_keys}")

    @property
    def table(self) -> pb.TableReference:
        return self._table

    @property
    def n_rows(self) -> pb.Cardinality:
        """The total number of rows in the table (not the training sample size). NULLs are part of the model."""
        return pb.Cardinality.of(self._n_rows)

    @property
    def columns(self) -> Sequence[pb.ColumnReference]:
        """All modelled columns in topological order (parents before children)."""
        return list(self._nodes)

    @property
    def nodes(self) -> Sequence[BayesNode]:
        """All nodes in topological order. This is the order that progressive sampling walks."""
        return list(self._nodes.values())

    @property
    def key_columns(self) -> Sequence[pb.ColumnReference]:
        return self._key_columns

    def node(self, column: pb.ColumnReference) -> BayesNode:
        return self._nodes[column]

    def discretizer(self, column: pb.ColumnReference) -> ColumnDiscretizer:
        return self._nodes[column].discretizer

    def weights(self, column: pb.ColumnReference) -> ColumnWeights:
        return self._nodes[column].weights

    def predict_distribution(
        self, evidence: Evidence | None = None, *, over: Sequence[pb.ColumnReference] = ()
    ) -> np.ndarray:
        """Computes |T| * P(evidence, over) using exact variable elimination.

        Parameters
        ----------
        evidence : Evidence | None
            Weight vectors for the constrained columns. Columns without predicates are omitted.
        over : Sequence[pb.ColumnReference]
            Columns to keep in the output instead of marginalizing them out (e.g. FactorJoin's join keys).

        Returns
        -------
        np.ndarray
            An array of shape ``tuple(node(c).cardinality for c in over)``. If `over` is empty, this is a 0-d array
            that holds the cardinality estimate. Codes are not dropped, so the NULL code of a key is still contained.
        """
        evidence = dict(evidence or {})
        for column, weights in evidence.items():
            if column not in self._nodes:
                raise KeyError(f"Column {column} is not part of the network for {self._table}")
            if weights.shape != (self._nodes[column].cardinality,):
                raise ValueError(f"Evidence for {column} has shape {weights.shape}")
        for column in over:
            if column not in self._nodes:
                raise KeyError(f"Column {column} is not part of the network for {self._table}")

        # Graph reduction (paper Sec. 5): nodes that are neither constrained, part of the output, nor ancestors of
        # such nodes are barren and marginalize to 1.
        relevant = self.ancestral_closure([*evidence, *over])
        if not relevant:
            return np.asarray(float(self._n_rows))
        if len(relevant) > _MAX_EINSUM_INDICES:
            raise ValueError(f"Too many relevant nodes for einsum: {len(relevant)}")

        # Variable elimination: the joint is the product of all relevant CPTs and evidence vectors, every variable
        # that is not part of the output is summed out. einsum picks the elimination order.
        subscript = {column: idx for idx, column in enumerate(relevant)}
        operands: list = []
        for column in relevant:
            node = self._nodes[column]
            operands += [node.cpt, [*(subscript[parent] for parent in node.parents), subscript[column]]]
            if column in evidence:
                operands += [evidence[column], [subscript[column]]]
        output_subscripts = [subscript[column] for column in over]

        probabilities = np.einsum(*operands, output_subscripts, optimize="greedy")
        return self._n_rows * probabilities

    def estimate_cardinality(self, evidence: Evidence) -> pb.Cardinality:
        return pb.Cardinality.of(float(self.predict_distribution(evidence)))

    def total_cardinality(self) -> pb.Cardinality:
        return pb.Cardinality.of(self._n_rows)

    def key_distribution(self, evidence: Evidence | None = None) -> np.ndarray:
        """FactorJoin entry point: |T| * P(evidence, keys) with one axis per key column (in `key_columns` order)."""
        if not self._key_columns:
            raise ValueError(f"Network for {self._table} has no key columns")
        return self.predict_distribution(evidence, over=self._key_columns)

    def ancestral_closure(self, columns: Iterable[pb.ColumnReference]) -> list[pb.ColumnReference]:
        """Computes the given columns and all their ancestors, in topological order.

        This is the graph reduction of the paper: nodes outside of the closure of the constrained (and output) nodes
        marginalize to 1 and can be skipped by every inference algorithm.
        """
        closure: set[pb.ColumnReference] = set()
        pending = list(columns)
        while pending:
            column = pending.pop()
            if column in closure:
                continue
            closure.add(column)
            pending.extend(self._nodes[column].parents)
        return [column for column in self._nodes if column in closure]  # keep topological order

    def __json__(self) -> pb.util.jsondict:
        return {
            "table": self._table,
            "n_rows": self._n_rows,
            "key_columns": list(self._key_columns),
            "nodes": list(self._nodes.values()),
        }

    @override
    def __repr__(self) -> str:
        edges = ", ".join(f"{parent} -> {node.column}" for node in self._nodes.values() for parent in node.parents)
        return f"BayesNetwork({self._table}, n_rows={self._n_rows}, edges=[{edges}])"


def _topological_order(nodes: Iterable[BayesNode]) -> dict[pb.ColumnReference, BayesNode]:
    pending = {node.column: node for node in nodes}
    ordered: dict[pb.ColumnReference, BayesNode] = {}
    for node in pending.values():
        missing_parents = [parent for parent in node.parents if parent not in pending]
        if missing_parents:
            raise ValueError(f"Parents of {node.column} are not part of the network: {missing_parents}")

    while pending:
        ready = [column for column, node in pending.items() if all(parent in ordered for parent in node.parents)]
        if not ready:
            raise ValueError(f"Network contains a cycle among {list(pending)}")
        for column in ready:
            ordered[column] = pending.pop(column)
    return ordered


def load_network_json(json_data: dict | str, *, spec: BayesCardSpec, database: pb.Database) -> BayesNetwork:
    """Re-creates a Bayes network from its JSON representation (see `BayesNetwork.__json__`).

    The `spec` is required to restore evidence weights that depend on it. The database is required to determine the
    data types of the columns, which are used to parse the stored values.
    """
    if isinstance(json_data, str):
        json_data = json.loads(json_data)

    nodes: list[BayesNode] = []
    for node_data in json_data["nodes"]:
        column = pb.parser.load_column_json(node_data["column"])
        parents = tuple(pb.parser.load_column_json(parent) for parent in node_data["parents"])
        discretizer = load_discretizer_json(node_data["discretizer"], column=column, database=database)
        weights = load_weights_json(
            node_data["weights"], column=column, discretizer=discretizer, spec=spec, database=database
        )
        cpt_data = node_data["cpt"]
        cpt = np.asarray(cpt_data["values"], dtype=float).reshape(cpt_data["shape"])
        nodes.append(BayesNode(column, discretizer, weights, parents, cpt, database.schema().datatype(column)))

    return BayesNetwork(
        table=pb.parser.load_table_json(json_data["table"]),
        n_rows=json_data["n_rows"],
        nodes=nodes,
        key_columns=[pb.parser.load_column_json(key) for key in json_data["key_columns"]],
    )


def fetch_sample(columns: Sequence[pb.ColumnReference], *, n_rows: int, database: pb.Database) -> list[tuple]:
    """Draws a uniform, row-aligned sample of (at most) `n_rows` rows over `columns` (all from the same table)."""
    if not pb.ColumnReference.all_bound(columns):
        unbound = ", ".join(str(col) for col in columns if not pb.ColumnReference.assert_bound(col))
        raise pb.UnboundColumnError(f"Unbound columns detected: {unbound}")

    table = columns[0].table
    random_order = pb.qal.OrderBy(pb.qal.Ordering(pb.qal.FunctionExpression("random")))
    sql = pb.qal.as_query(
        pb.qal.Select.create_for(columns),
        pb.qal.From.create_for(table),
        random_order,
        pb.qal.Limit(limit=n_rows),
    )
    result_set = database.execute_query(sql, raw=True)
    return [tuple(row) for row in result_set or []]


def fetch_frequencies(
    columns: Sequence[pb.ColumnReference], *, database: pb.Database
) -> tuple[list[tuple], np.ndarray]:
    """Computes the exact frequencies of all value combinations of `columns` (including NULL groups) on the full table."""
    if not pb.ColumnReference.all_bound(columns):
        unbound = ", ".join(str(col) for col in columns if not pb.ColumnReference.assert_bound(col))
        raise pb.UnboundColumnError(f"Unbound columns detected: {unbound}")

    table = columns[0].table
    select_clause = pb.qal.Select(
        [*(pb.qal.Projection.column(col) for col in columns), pb.qal.Projection.count_star("freq")]
    )
    sql = pb.qal.as_query(select_clause, pb.qal.From.create_for(table), pb.qal.GroupBy.create_for(columns))
    result_set = database.execute_query(sql, raw=True) or []
    groups = [tuple(row[:-1]) for row in result_set]
    counts = np.array([row[-1] for row in result_set], dtype=float)
    return groups, counts


def default_column_model(
    column: pb.ColumnReference, *, spec: BayesCardSpec, database: pb.Database
) -> tuple[ColumnDiscretizer, ColumnWeights]:
    """Creates the default BayesCard discretizer and the matching evidence weights, based on the column's type.

    Categorical columns share a single *GROUP BY* scan between the discretizer and its weights.
    """
    if not pb.ColumnReference.assert_bound(column):
        raise pb.UnboundColumnError(column)

    match detect_target_type(column, spec=spec, database=database):
        case "boolean":
            discretizer = BooleanDiscretizer.create_online(column, spec=spec, database=database)
            return discretizer, FrequencyWeights.create_online(column, discretizer=discretizer, database=database)

        case "categorical":
            statistics_catalog = pb.db.PreciseStatistics(database)
            mcvs = statistics_catalog.most_common_values(column, k=spec.mcv_size)
            result_set = fetch_value_frequencies(column, database=database)
            discretizer = CategoricalDiscretizer.from_frequencies(
                result_set,
                column=column,
                mcv_labels={value: idx for idx, value in enumerate(mcvs.values)},
                total_mcv_freq=sum(mcvs.frequencies),
                null_frac=statistics_catalog.null_frac(column),
                total_card=int(statistics_catalog.total_rows(column.table)),
                database=database,
                spec=spec,
            )
            weights = FrequencyWeights(
                discretizer,
                values=[value for value, _ in result_set],
                frequencies=[freq for _, freq in result_set],
            )
            return discretizer, weights

        case "continuous":
            discretizer = ContinuousDiscretizer.create_online(column, spec=spec, database=database)
            return discretizer, CoverageWeights(discretizer, spec=spec)


def learn_chow_liu_tree(
    codes: Mapping[pb.ColumnReference, np.ndarray], *, root: pb.ColumnReference
) -> dict[pb.ColumnReference, pb.ColumnReference | None]:
    """Learns a Chow-Liu tree over the discretized `codes` and orients it away from `root`.

    Returns the parent of each column (``None`` for the root).
    """
    columns = list(codes)
    graph = nx.Graph()
    graph.add_nodes_from(columns)
    for col_a, col_b in itertools.combinations(columns, 2):
        mut_inf = sklearn.metrics.mutual_info_score(codes[col_a], codes[col_b]) if len(codes[col_a]) else 0.0
        graph.add_edge(col_a, col_b, weight=mut_inf)

    tree = nx.maximum_spanning_tree(graph, weight="weight", algorithm="kruskal")
    parents: dict[pb.ColumnReference, pb.ColumnReference | None] = {root: None}
    for parent, child in nx.bfs_edges(tree, root):
        parents[child] = parent
    return parents


def fit_cpt(
    column: pb.ColumnReference,
    *,
    parents: Sequence[pb.ColumnReference],
    discretizers: Mapping[pb.ColumnReference, ColumnDiscretizer],
    database: pb.Database,
) -> np.ndarray:
    """Computes the maximum-likelihood CPT P(column | parents) from the full table.

    Parent configurations that never occur receive a uniform distribution (like pgmpy's MLE in the reference).
    """
    family = [*parents, column]
    groups, counts = fetch_frequencies(family, database=database)

    shape = tuple(discretizers[col].shape[0] for col in family)
    joint = np.zeros(shape, dtype=float)
    if groups:
        family_codes = tuple(
            discretizers[col].discretize_batch([group[i] for group in groups]) for i, col in enumerate(family)
        )
        np.add.at(joint, family_codes, counts)

    totals = joint.sum(axis=-1, keepdims=True)
    uniform = np.full_like(joint, 1.0 / shape[-1])
    return np.divide(joint, totals, out=uniform, where=totals > 0)


def build_network(
    table: pb.TableReference,
    *,
    spec: BayesCardSpec,
    schema: BayesCardSchema,
    database: pb.Database,
    verbose: bool | pb.util.Logger = False,
) -> BayesNetwork:
    """Builds the Bayes network for `table` as described by its `NetworkSpec` in `schema`.

    The procedure follows the reference implementation:

    1. Discretize every column, using the pre-built scheme if the spec provides one and the default BayesCard
       strategy otherwise.
    2. Learn a Chow-Liu tree on a uniform sample of `spec.n_training_samples` rows. The first column of the spec is
       the root (the reference uses ``root=0``, i.e. the first column of the data frame).
    3. Fit the CPTs on the full table (the reference fits pgmpy on the full discretized table, too). We compute the
       counts in the database via *GROUP BY* over each node's family instead of materializing the table.
    """
    log = wrap_logger(verbose)
    network_spec = schema[table]
    columns = network_spec.all_columns
    n_rows = pb.db.PreciseStatistics(database).total_rows(table)

    discretizers: dict[pb.ColumnReference, ColumnDiscretizer] = {}
    weights: dict[pb.ColumnReference, ColumnWeights] = {}
    for col in columns:
        prebuilt = network_spec.discretizers.get(col)
        if prebuilt is None:
            log(f"Creating default discretizer for {col}")
            discretizers[col], weights[col] = default_column_model(col, spec=spec, database=database)
            continue

        discretizers[col] = prebuilt
        prebuilt_weights = network_spec.weights.get(col)
        if prebuilt_weights is None:
            log(f"Computing frequency weights for pre-built discretizer of {col}")
            prebuilt_weights = FrequencyWeights.create_online(col, discretizer=prebuilt, database=database)
        weights[col] = prebuilt_weights

    if not columns:
        log(f"No columns to model for {table}")
        return BayesNetwork(table=table, n_rows=n_rows, nodes=[], key_columns=network_spec.key_columns)

    log(f"Sampling {spec.n_training_samples} rows from {table} for structure learning")
    sample = fetch_sample(columns, n_rows=spec.n_training_samples, database=database)
    sample_codes = {
        col: discretizers[col].discretize_batch([row[i] for row in sample]) for i, col in enumerate(columns)
    }

    log(f"Learning Chow-Liu tree over {len(columns)} columns")
    structure = learn_chow_liu_tree(sample_codes, root=columns[0])

    nodes: list[BayesNode] = []
    for col in columns:
        parent = structure[col]
        parents = (parent,) if parent is not None else ()
        log(f"Fitting CPT for {col}" + (f" given {parent}" if parent is not None else ""))
        cpt = fit_cpt(col, parents=parents, discretizers=discretizers, database=database)
        datatype = database.schema().datatype(col)
        nodes.append(BayesNode(col, discretizers[col], weights[col], parents, cpt, datatype))

    return BayesNetwork(table=table, n_rows=n_rows, nodes=nodes, key_columns=network_spec.key_columns)


type ConstraintMap = dict[pb.ColumnReference, ColumnConstraint]


class Predicate2EvidenceWalker(pb.qal.PredicateVisitor[ConstraintMap]):
    """Translates the filter predicates of a single table into evidence for its Bayes network.

    The walker follows the query model of the reference implementation (`parse_query_single_table` and
    `construct_table_query`): a conjunction of simple filters ``column <op> constant`` with ``op`` in
    ``=, <, <=, >, >=, IN`` (BETWEEN is the conjunction of ``>=`` and ``<=``). Filters on the same column are
    intersected. Everything else (``LIKE``, ``NOT``, ``OR``, filters on columns that are not part of the network, or
    non-constant operands) is not supported by BayesCard. Such predicates are ignored with a warning
    (`warnings.warn`), i.e. they are treated as if they would not filter anything.

    As a consequence of our explicit NULL code, ``IS NULL`` and ``IS NOT NULL`` are supported, too. The reference
    removes all NULL rows instead. Beyond the reference, ``<>`` and ``NOT IN`` are supported as the complement of
    ``=`` and ``IN`` (without NULLs).

    Literals are always cast to the data type of their column (`cast_value`), regardless of how the query types them.
    We deliberately do not emulate SQL's type promotion rules: e.g. ``date_col = TIMESTAMP '2020-01-01 12:00:00'``
    is estimated as ``date_col = DATE '2020-01-01'``. `cast_value` raises an error for type combinations that it does
    not know yet. Such errors are not treated as unsupported predicates, but propagate, so that the missing conversion
    can be added to `cast_value`.

    The visitor methods produce intermediate per-column constraints. Use `translate` to obtain the final evidence.

    Examples
    --------
    >>> walker = Predicate2EvidenceWalker(network)
    >>> evidence = walker.translate(query.filters_for(table))
    >>> network.estimate_cardinality(evidence)
    """

    def __init__(self, network: BayesNetwork) -> None:
        self._network = network

    def translate(self, predicate: pb.qal.AbstractPredicate | None) -> Evidence:
        """Computes the evidence for all filters in `predicate`. Unsupported filters are skipped."""
        if predicate is None:
            return {}
        constraints = predicate.accept_visitor(self)
        return {
            column: constraint_weights(self._network.weights(column), constraint)
            for column, constraint in constraints.items()
        }

    @override
    def visit_binary_predicate(self, predicate: pb.qal.BinaryPredicate, *args, **kwargs) -> ConstraintMap:
        simplified = self._simplify(predicate)
        if simplified is None:
            return {}
        column = self._network_column(simplified, predicate)
        if column is None:
            return {}

        value = self._cast(column, simplified.value)
        match simplified.operation:
            case pb.qal.BinaryOperator.Equal:
                constraint = ColumnConstraint.equal(value)
            case pb.qal.BinaryOperator.NotEqual:
                constraint = ColumnConstraint.not_equal(value)
            case pb.qal.BinaryOperator.Less:
                constraint = ColumnConstraint(upper=value, upper_inclusive=False)
            case pb.qal.BinaryOperator.LessEqual:
                constraint = ColumnConstraint(upper=value, upper_inclusive=True)
            case pb.qal.BinaryOperator.Greater:
                constraint = ColumnConstraint(lower=value, lower_inclusive=False)
            case pb.qal.BinaryOperator.GreaterEqual:
                constraint = ColumnConstraint(lower=value, lower_inclusive=True)
            case _:
                return self._unsupported(predicate, f"operator {simplified.operation.value}")

        return self._constraint_for(column, constraint, predicate)

    @override
    def visit_in_predicate(self, predicate: pb.qal.InPredicate, *args, **kwargs) -> ConstraintMap:
        simplified = self._simplify(predicate)
        if simplified is None:
            return {}
        column = self._network_column(simplified, predicate)
        if column is None:
            return {}

        values = [self._cast(column, value) for value in simplified.value]
        match simplified.operation:
            case pb.qal.BinaryOperator.In:
                constraint = ColumnConstraint.equal(*values)
            case pb.qal.BinaryOperator.NotIn:
                constraint = ColumnConstraint.not_equal(*values)
            case _:
                return self._unsupported(predicate, f"operator {simplified.operation.value}")
        return self._constraint_for(column, constraint, predicate)

    @override
    def visit_between_predicate(self, predicate: pb.qal.BetweenPredicate, *args, **kwargs) -> ConstraintMap:
        # The reference has no dedicated BETWEEN syntax, but BETWEEN a AND b is just col >= a AND col <= b.
        simplified = self._simplify(predicate)
        if simplified is None:
            return {}
        column = self._network_column(simplified, predicate)
        if column is None:
            return {}

        lower, upper = (self._cast(column, value) for value in simplified.value)
        constraint = ColumnConstraint(lower=lower, lower_inclusive=True, upper=upper, upper_inclusive=True)
        return self._constraint_for(column, constraint, predicate)

    @override
    def visit_unary_predicate(self, predicate: pb.qal.UnaryPredicate, *args, **kwargs) -> ConstraintMap:
        simplified = self._simplify(predicate)
        if simplified is None:
            return {}
        column = self._network_column(simplified, predicate)
        if column is None:
            return {}

        match simplified.operation:
            case pb.qal.UnaryOperator.IsNull:
                constraint = ColumnConstraint(is_null=True)
            case pb.qal.UnaryOperator.IsNotNull:
                constraint = ColumnConstraint(is_null=False)
            case _:
                return self._unsupported(predicate, f"operator {simplified.operation.value}")

        return self._constraint_for(column, constraint, predicate)

    @override
    def visit_not_predicate(self, predicate: pb.qal.NotPredicate, *args, **kwargs) -> ConstraintMap:
        return self._unsupported(predicate, "negation")

    @override
    def visit_and_predicate(self, predicate: pb.qal.AndPredicate, *args, **kwargs) -> ConstraintMap:
        merged: ConstraintMap = {}
        for child in predicate.children:
            for column, constraint in child.accept_visitor(self, *args, **kwargs).items():
                merged[column] = merged[column].intersect(constraint) if column in merged else constraint
        return merged

    @override
    def visit_or_predicate(self, predicate: pb.qal.OrPredicate, *args, **kwargs) -> ConstraintMap:
        return self._unsupported(predicate, "disjunction")

    def _simplify(self, predicate: pb.qal.AbstractPredicate) -> pb.qal.SimpleFilter | None:
        simplified = pb.qal.SimpleFilter.attempt_wrap(predicate)
        if simplified is None:
            self._unsupported(predicate, "not a simple filter")
        return simplified

    def _network_column(
        self, simplified: pb.qal.SimpleFilter, predicate: pb.qal.AbstractPredicate
    ) -> pb.ColumnReference | None:
        """The (alias-free) column of the filter, or *None* (with a warning) if the network does not model it."""
        column = simplified.column.drop_table_alias()
        if column not in self._network.columns:
            self._unsupported(predicate, f"column {column} is not part of the network")
            return None
        return column

    def _cast(self, column: pb.ColumnReference, value: Any) -> Any:
        # Errors are intentionally not caught: an unknown type combination must be added to cast_value.
        return cast_value(value, datatype=self._network.node(column).datatype)

    def _constraint_for(
        self, column: pb.ColumnReference, constraint: ColumnConstraint, predicate: pb.qal.AbstractPredicate
    ) -> ConstraintMap:
        try:
            # Validate the predicate in isolation, such that an unsupported filter does not poison the remaining
            # filters on the same column once they are intersected.
            constraint_weights(self._network.weights(column), constraint)
        except UnsupportedConstraintError as e:
            return self._unsupported(predicate, str(e))

        return {column: constraint}

    def _unsupported(self, predicate: pb.qal.AbstractPredicate, reason: str) -> ConstraintMap:
        warnings.warn(f"BayesCard does not support predicate {predicate} ({reason}), ignoring it", stacklevel=2)
        return {}


class _SupportedFilterColumns(Predicate2EvidenceWalker):
    """Determines the columns that `Predicate2EvidenceWalker` can turn into evidence, without a network.

    Reuses the walker's visitor methods, so that the supported predicate shapes and operators are defined in exactly
    one place. Values are not cast, network membership and weights are not checked, and unsupported predicates are
    skipped silently.
    """

    def __init__(self) -> None:
        super().__init__(None)  # type: ignore - the network is never accessed

    def columns(self, predicate: pb.qal.AbstractPredicate) -> list[pb.ColumnReference]:
        return list(predicate.accept_visitor(self))

    @override
    def visit_and_predicate(self, predicate: pb.qal.AndPredicate, *args, **kwargs) -> ConstraintMap:
        # Only the columns matter. Intersecting the (uncast) constraints could compare incompatible literals.
        merged: ConstraintMap = {}
        for child in predicate.children:
            merged.update(child.accept_visitor(self, *args, **kwargs))
        return merged

    @override
    def _network_column(
        self, simplified: pb.qal.SimpleFilter, predicate: pb.qal.AbstractPredicate
    ) -> pb.ColumnReference | None:
        return simplified.column.drop_table_alias()

    @override
    def _cast(self, column: pb.ColumnReference, value: Any) -> Any:
        return value

    @override
    def _constraint_for(
        self, column: pb.ColumnReference, constraint: ColumnConstraint, predicate: pb.qal.AbstractPredicate
    ) -> ConstraintMap:
        return {column: constraint}

    @override
    def _unsupported(self, predicate: pb.qal.AbstractPredicate, reason: str) -> ConstraintMap:
        return {}


def supported_filter_columns(predicate: pb.qal.AbstractPredicate) -> list[pb.ColumnReference]:
    """The (alias-free) columns of all filters in `predicate` that BayesCard can use as evidence.

    Columns that only occur in unsupported filters (e.g. ``LIKE``, ``OR``, ``NOT``) are not part of the result, since
    the networks would never receive evidence for them.
    """
    return _SupportedFilterColumns().columns(predicate)
