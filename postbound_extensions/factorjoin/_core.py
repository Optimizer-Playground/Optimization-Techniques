from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import postbound as pb

BaseEstimatorKind = Literal["bayescard", "sampling", "custom"]


@dataclass(frozen=True)
class FactorJoinSpec:
    """All configuration parameters of FactorJoin. The defaults follow the paper's experiments (Sec. 6.1).

    Binning
    -------
    bins_k : int
        Number of bins per key group, determined by GBSA (paper: k=100, the best end-to-end setting of its ablation over
        k). The reference uses 200 bins for STATS and hard-coded, workload-derived budgets for IMDB, neither of
        which is reproduced. Single-key groups receive all k bins, groups with unique keys at most k+1 (see `gbsa`).

    Single-table estimators
    -----------------------
    base_estimators : BaseEstimatorKind
        The single-table estimator that provides the binned key distributions of the filtered tables. ``"bayescard"``
        (the paper's default for STATS-CEB) builds one BayesCard network per table, ``"sampling"`` (the paper's
        default for IMDB-JOB) uses `RandomSampler`, and ``"custom"`` uses a caller-provided `EstimatorFactory`.
    sample_frac : float
        Sampling rate of `RandomSampler` (paper: 1%). Only used with ``"sampling"``.
    min_sample_size : int
        Minimum number of rows that `RandomSampler` samples per table (tables with fewer rows are used completely).
        Not part of the paper. The reference samples tables with fewer than 1000 rows completely and all others at the
        sampling rate (``Sampling/create_binned_cols.py:39``). Our minimum also applies to larger tables whose sample
        at the sampling rate would be smaller than the minimum. Only used with ``"sampling"``.

    Randomness
    ----------
    seed : int | None
        Seed for GBSA (the assignment of values that a key does not contain to bins). The samples of `RandomSampler`
        are drawn by the database and are not affected. BayesCard is configured by its own `BayesCardSpec`.
    """

    bins_k: int = 100

    base_estimators: BaseEstimatorKind = "bayescard"

    sample_frac: float = 0.01
    min_sample_size: int = 1000

    seed: int | None = 0

    def __post_init__(self) -> None:
        if self.bins_k <= 0:
            raise ValueError("bins_k must be positive")
        if self.base_estimators not in ("bayescard", "sampling", "custom"):
            raise ValueError(f"Unknown base estimator: {self.base_estimators}")
        if not 0.0 < self.sample_frac <= 1.0:
            raise ValueError("sample_frac must be in (0, 1]")
        if self.min_sample_size < 0:
            raise ValueError("min_sample_size must not be negative")

    @staticmethod
    def default() -> FactorJoinSpec:
        return FactorJoinSpec()

    def describe(self) -> pb.util.jsondict:
        return asdict(self)
