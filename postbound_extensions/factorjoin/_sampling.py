from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import postbound as pb

from ._base import EstimatorFactory
from ._binning import Binning, calculate_bin_counts
from ._core import FactorJoinSpec


class RandomSampler:
    """Single-table estimator based on a uniform random sample of the table (the paper's default for IMDB-JOB).

    The paper estimates the factors of IMDB-JOB "by sampling with a 1% sampling rate" (Sec. 6.1). Every call with
    filters draws a fresh uniform sample of `sample_size` rows inside the database (``ORDER BY random() LIMIT n``),
    applies the filters to it and scales the matching rows by ``|T| / sample_size``. Consequently, estimates of
    different calls are not consistent with each other (inherent to the paper's uniform sampling). The reference
    instead materializes one Bernoulli sample per table once; we do not modify the database.

    If no sampled row satisfies the filters, we follow the reference (``load_sample.py:41-44``): the filtered table is
    assumed to contain a single sampled row (i.e. ``|T| / sample_size`` rows), distributed like the unfiltered table.
    The paper does not specify this case, and an estimate of 0 would turn the bound of every intermediate that
    contains the table into 0. Different from the reference, tables whose sample contains all rows (see
    `min_sample_size`) are estimated as 0 in this case, since no row of the table satisfies the filters.

    Without filters, the table is not sampled: its exact key distribution (cached) and size are returned, as in the
    reference (``load_sample.py:62``).

    Parameters
    ----------
    table : pb.TableReference
        The (non-aliased) table to sample.
    binning : Mapping[pb.ColumnReference, Binning]
        The binning of the join keys. Keys of other tables are ignored.
    sample_frac : float
        The sampling rate.
    min_sample_size : int
        The minimum number of sampled rows. Tables with fewer rows are used completely.
    database : pb.Database
        The database that contains the table.
    """

    @staticmethod
    def factory(spec: FactorJoinSpec) -> EstimatorFactory:
        """Creates an `EstimatorFactory` that builds a random sampler for each table."""

        def make_sampler(
            table: pb.TableReference, binning: Mapping[pb.ColumnReference, Binning], database: pb.Database
        ) -> RandomSampler:
            return RandomSampler(
                table,
                binning=binning,
                sample_frac=spec.sample_frac,
                min_sample_size=spec.min_sample_size,
                database=database,
            )

        return make_sampler

    def __init__(
        self,
        table: pb.TableReference,
        *,
        binning: Mapping[pb.ColumnReference, Binning],
        sample_frac: float,
        min_sample_size: int,
        database: pb.Database,
    ) -> None:
        self._table = table
        self._database = database

        self._binning = dict(binning)
        self._sample_frac = sample_frac
        self._total_card = int(pb.db.PreciseStatistics(self._database).total_rows(self._table))
        self._sample_size = max(round(self._sample_frac * self._total_card), min(min_sample_size, self._total_card))
        self._unfiltered_dists: dict[tuple[pb.ColumnReference, ...], np.ndarray] = {}

    def key_distribution(
        self, filters: pb.qal.AbstractPredicate | None, *, keys: Sequence[pb.ColumnReference]
    ) -> np.ndarray:
        """Estimates the number of filtered rows per bin (resp. 2-D cell) of one or two keys, see `SingleTableEstimator`.

        Sampled rows with a NULL key or a value without a bin are skipped.
        """
        if not keys:
            raise ValueError("At least one key must be provided")
        if len(keys) > 2:
            raise ValueError("Only one or two keys are supported")

        keys = [col.drop_table_alias() for col in keys]
        if filters is None:
            return self._unfiltered_distribution(keys)

        out_shape = tuple(len(self._binning[key]) for key in keys)
        abs_dist = np.zeros(out_shape, dtype=np.int64)

        sample_with = self._sample_cte()
        rebound_columns = {col: col.bind_to(sample_with.target_table) for col in filters.columns()}
        filters = pb.transform.rename_columns_in_predicate(filters, rebound_columns)

        sample_keys = [col.bind_to(sample_with.target_table) for col in keys]

        filter_cte = pb.qal.CommonTableExpression([sample_with])
        filter_select = pb.qal.Select(
            [pb.qal.Projection.column(key) for key in sample_keys] + [pb.qal.Projection.count_star()]
        )
        filter_from = pb.qal.From.create_for(sample_with.target_table)
        filter_where = pb.qal.Where(filters) if filters is not None else None
        filter_group = pb.qal.GroupBy.create_for(sample_keys)
        filter_query = pb.qal.as_query(filter_cte, filter_select, filter_from, filter_where, filter_group)

        result_set = self._database.execute_query(filter_query, raw=True)
        assert result_set is not None

        matching_rows = 0
        for row in result_set:
            key_values = row[:-1]
            count = row[-1]
            matching_rows += count
            bin_indices = tuple(self._resolve_bin(key, value) for key, value in zip(keys, key_values))
            if any(idx == Binning.NO_BIN for idx in bin_indices):
                continue

            abs_dist[bin_indices] += count

        if matching_rows == 0:
            unfiltered = self._unfiltered_distribution(keys)
            return unfiltered / max(self._total_card, 1) * self._empty_sample_card()

        distribution = abs_dist / self._sample_size * self._total_card
        return distribution

    def total_cardinality(self, filters: pb.qal.AbstractPredicate | None) -> pb.Cardinality:
        """Estimates the number of rows of the filtered table from a fresh sample (exact without filters)."""
        if filters is None:
            return pb.Cardinality.of(self._total_card)

        sample_with = self._sample_cte()

        rebound_columns = {col: col.bind_to(sample_with.target_table) for col in filters.columns()}
        filters = pb.transform.rename_columns_in_predicate(filters, rebound_columns)

        filter_cte = pb.qal.CommonTableExpression([sample_with])
        filter_select = pb.qal.Select.count_star()
        filter_from = pb.qal.From.create_for(sample_with.target_table)
        filter_where = pb.qal.Where(filters)
        filter_query = pb.qal.as_query(filter_cte, filter_select, filter_from, filter_where)

        sampled_card = self._database.execute_query(filter_query)
        if sampled_card == 0:
            return pb.Cardinality.of(round(self._empty_sample_card()))
        total = round((sampled_card / self._sample_size) * self._total_card)
        return pb.Cardinality.of(total)

    def _empty_sample_card(self) -> float:
        """The size of a filtered table whose sample contains no matching row: one sampled row, scaled up.

        If the sample contains the entire table, no row satisfies the filters and the size is exactly 0.
        """
        if self._sample_size >= self._total_card:
            return 0.0
        return self._total_card / self._sample_size

    def _unfiltered_distribution(self, keys: Sequence[pb.ColumnReference]) -> np.ndarray:
        """The exact key distribution of the entire table (cached per key combination).

        The paper leaves open how tables without filter predicates are handled. Following the reference implementation
        (``load_sample.py:62`` uses ``get_ground_truth_no_filter``), we do not sample them: without filters, the factor
        of a table is its unconditional key distribution (Lemma 1), which is a property of the data, just like the
        exact table size that `total_cardinality` returns. Sampling is only used to estimate filter predicates.
        """
        cache_key = tuple(keys)
        distribution = self._unfiltered_dists.get(cache_key)
        if distribution is None:
            counts = calculate_bin_counts(keys, binning=self._binning, database=self._database)
            distribution = counts.astype(np.float64)
            self._unfiltered_dists[cache_key] = distribution
        return distribution.copy()

    def _sample_cte(self) -> pb.qal.WithQuery:
        random_col = pb.ColumnReference("rnd")
        sample_select = pb.qal.Select(
            [pb.qal.Projection.star(), pb.qal.Projection(pb.qal.as_func_expr("random"), random_col.name)]
        )
        sample_from = pb.qal.From.create_for(self._table)
        sample_order = pb.qal.OrderBy.create_for(random_col)
        sample_limit = pb.qal.Limit(limit=self._sample_size)
        sample_with = pb.qal.WithQuery(
            pb.qal.as_query(sample_select, sample_from, sample_order, sample_limit), "samples"
        )
        return sample_with

    def _resolve_bin(self, column: pb.ColumnReference, value: Any) -> int:
        binning = self._binning.get(column)
        if binning is None:
            raise ValueError(f"No binning found for column {column}")
        return binning.bin_of(value)
