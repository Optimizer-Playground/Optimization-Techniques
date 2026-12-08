from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import numpy as np
import postbound as pb

from ._binning import Binning


class SingleTableEstimator(Protocol):
    """Provides the factors of FactorJoin: the binned key distribution of a filtered base table (Lemma 1).

    FactorJoin itself only combines single-table estimates. Which model produces them is pluggable (paper Sec. 3.3):
    the paper uses BayesCard for STATS-CEB (`BayesCard`) and uniform sampling for IMDB-JOB (`RandomSampler`).

    All methods receive the filter predicates of a single table, or *None* if the table is not filtered. The
    predicates may reference the table under an alias. Implementations decide which predicates they support.
    """

    def key_distribution(
        self, filters: pb.qal.AbstractPredicate | None, *, keys: Sequence[pb.ColumnReference]
    ) -> np.ndarray:
        """Estimates the number of filtered rows per bin of the given join keys.

        Parameters
        ----------
        filters : pb.qal.AbstractPredicate | None
            The filter predicates of the table.
        keys : Sequence[pb.ColumnReference]
            One or two (possibly aliased) join keys of the table. The factor graph requests two keys if the table joins
            over exactly two keys in the query, and one key otherwise.

        Returns
        -------
        np.ndarray
            Array with one axis per key (in the order of `keys`), each of length ``n_bins`` of the key's binning.
            Entry ``[b1, ..., bn]`` is the estimated *absolute* number of filtered rows whose keys fall into the bins
            ``b1, ..., bn``. Rows with a NULL key (or a value without a bin) belong to no bin, so the array sums to
            the number of filtered rows whose keys are all non-NULL.
        """
        ...

    def total_cardinality(self, filters: pb.qal.AbstractPredicate | None) -> pb.Cardinality:
        """Estimates the number of rows of the filtered table, including rows with NULL keys.

        This is the estimate for base tables, for tables that are not joined in a (sub-)query and the scaling factor of
        tables that join over more than two keys (see `FactorGraph.from_query`).
        """
        ...


EstimatorFactory = Callable[
    [pb.TableReference, Mapping[pb.ColumnReference, Binning], pb.Database], SingleTableEstimator
]
"""Builds the `SingleTableEstimator` of a (non-aliased) table during the offline phase.

It receives the table, the binning of all join keys (the estimator must use these bins, see `KeyBinning`) and the
database. `BayesCard.factory` and `RandomSampler.factory` create the factories of the built-in estimators.
"""
