from __future__ import annotations

import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

import numpy as np
import postbound as pb

from ..bayescard._discretize import fetch_value_frequencies
from ..util import wrap_logger
from ._core import FactorJoinSpec


def _smallest_int(n_bins):
    """The smallest integer type that can hold the given number of bins."""
    if n_bins <= np.iinfo(np.int8).max:
        return np.int8
    elif n_bins <= np.iinfo(np.int16).max:
        return np.int16
    elif n_bins <= np.iinfo(np.int32).max:
        return np.int32
    else:
        return np.int64


class Binning[T]:
    """Assignment of the values of a key group to bins, where a bin is an arbitrary set of values.

    GBSA places values according to their frequency, not according to the values themselves. Therefore, bins are not
    intervals and the bin of a value cannot be computed from bin boundaries. Instead, the binning stores the entire
    (non-NULL) domain of the key group: a sorted array of all values and a parallel array with the bin of each value.
    Lookups use binary search and are vectorized for batches of values.

    Values that are not part of the domain (e.g. filter literals that do not occur in the data) and NULL belong to no
    bin. Their bin index is `NO_BIN`. Since no join partner for such a value existed when the binning was built, they
    behave like NULL keys of an equi-join.

    Since the domain can be large (millions of values on IMDB), the binning is persisted out-of-band: `store` writes the
    arrays to a NumPy ``.npz`` archive and the JSON representation (`__json__`) only links to that archive. `load` and
    `from_json` are the inverse operations.

    Parameters
    ----------
    bins : Sequence[Collection[T]]
        The values of each bin. The bins must be disjoint and must not contain NULL. All values must be comparable
        with each other (e.g. all integers or all strings). Empty bins are allowed and keep their index.
    """

    NO_BIN: int = -1
    """Bin index of values that do not belong to any bin (NULL and values outside of the domain)."""

    JSON_TYPE: str = "factorjoin-binning"
    """Value of the ``"type"`` key in the JSON representation."""

    def __init__(self, bins: Sequence[Collection[T]]) -> None:
        self._n_bins = len(bins)
        dtype = _smallest_int(self._n_bins)
        sizes = [len(b) for b in bins]
        values = np.concatenate([np.asarray(list(b)) for b in bins]) if sum(sizes) else np.asarray([])
        bin_ids = np.repeat(np.arange(self._n_bins, dtype=dtype), sizes)

        order = np.argsort(values, kind="stable")
        self._domain = values[order]
        self._bin_ids = bin_ids[order]
        if len(self._domain) > 1 and np.any(self._domain[1:] == self._domain[:-1]):
            duplicates = np.unique(self._domain[1:][self._domain[1:] == self._domain[:-1]])
            raise ValueError(f"Bins must be disjoint, but these values occur in multiple bins: {duplicates[:10]}")
        self._archive: Path | None = None

    @staticmethod
    def load(path: Path | str) -> Binning:
        """Reads a binning from an archive that was created by `store`."""
        path = Path(path)
        with np.load(path, allow_pickle=False) as archive:
            binning = Binning._from_sorted_domain(archive["values"], archive["bin_ids"], n_bins=int(archive["n_bins"]))
        binning._archive = path
        return binning

    @staticmethod
    def from_json(json_data: dict[str, Any]) -> Binning:
        """Loads the binning that is linked in the JSON representation created by `__json__`."""
        if json_data.get("type") != Binning.JSON_TYPE:
            raise ValueError(f"Not a FactorJoin binning: type {json_data.get('type')!r}")
        binning = Binning.load(json_data["archive"])
        if binning.n_bins != json_data["n_bins"]:
            raise ValueError(
                f"Archive {binning.archive} has {binning.n_bins} bins, but the catalog expects {json_data['n_bins']}"
            )
        return binning

    @staticmethod
    def _from_sorted_domain(domain: np.ndarray, bin_ids: np.ndarray, *, n_bins: int) -> Binning:
        """Builds the binning directly from its internal representation (`domain` sorted and free of duplicates)."""
        binning = Binning.__new__(Binning)
        binning._n_bins = n_bins
        binning._domain = domain
        binning._bin_ids = bin_ids.astype(_smallest_int(n_bins))
        binning._archive = None
        return binning

    @property
    def n_bins(self) -> int:
        """The number of bins. Bin indexes range from 0 to ``n_bins - 1``."""
        return self._n_bins

    @property
    def archive(self) -> Path | None:
        """The ``.npz`` archive that contains this binning, if it was stored or loaded. Otherwise ``None``."""
        return self._archive

    def __len__(self) -> int:
        return self._n_bins

    def __json__(self) -> pb.util.jsondict:
        """Links the binning's archive. The binning must have been stored (or loaded) before."""
        if self._archive is None:
            raise RuntimeError("The binning has not been stored yet. Call store() before serializing it to JSON.")
        return {"type": Binning.JSON_TYPE, "n_bins": self._n_bins, "archive": str(self._archive)}

    def bin_of(self, value: T | None) -> int:
        """The bin of a single value, `NO_BIN` for NULL and values outside of the domain."""
        if value is None:
            return Binning.NO_BIN
        return int(self.bins_of([value])[0])

    def bins_of(self, values: Iterable[T | None]) -> np.ndarray:
        """The bin of every value (vectorized). NULL and values outside of the domain get `NO_BIN`."""
        values = np.asarray(values if isinstance(values, np.ndarray) else list(values))
        bins = np.full(len(values), Binning.NO_BIN, dtype=self._bin_ids.dtype)
        if len(values) == 0 or len(self._domain) == 0:
            return bins

        if values.dtype == object:  # NULLs (None) force an object array, compare only the actual values
            non_null = np.fromiter((v is not None for v in values), dtype=bool, count=len(values))
            lookup = np.asarray(values[non_null].tolist())
        else:
            non_null = np.ones(len(values), dtype=bool)
            lookup = values
        if len(lookup) == 0:
            return bins

        positions = np.searchsorted(self._domain, lookup)
        np.clip(positions, 0, len(self._domain) - 1, out=positions)
        found = self._domain[positions] == lookup
        target = np.flatnonzero(non_null)
        bins[target[found]] = self._bin_ids[positions[found]]
        return bins

    def bins(self) -> list[np.ndarray]:
        """The values of every bin (sorted), i.e. the inverse of the constructor."""
        order = np.argsort(self._bin_ids, kind="stable")  # domain is sorted, so values within a bin stay sorted
        boundaries = np.searchsorted(self._bin_ids[order], np.arange(self._n_bins + 1))
        return [self._domain[order[boundaries[b] : boundaries[b + 1]]] for b in range(self._n_bins)]

    def store(self, path: Path | str) -> Path:
        """Writes the binning to a (compressed) NumPy ``.npz`` archive and links it for `__json__`.

        The archive contains the sorted domain (``values``), the bin of every value (``bin_ids``) and the number of bins
        (``n_bins``, which also covers empty bins). Values must have a native NumPy type (numbers, strings, datetime64),
        because archives are loaded without pickle support.

        Parameters
        ----------
        path : Path | str
            The archive file. A missing ``.npz`` suffix is added. Parent directories are created if necessary and an
            existing archive is overwritten.

        Returns
        -------
        Path
            The archive that was written.
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        if self._domain.dtype == object:
            raise TypeError(
                "Cannot store a binning whose values have no native NumPy type (they would require pickle). "
                f"Example value: {self._domain[0]!r} ({type(self._domain[0]).__name__})"
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, values=self._domain, bin_ids=self._bin_ids, n_bins=np.asarray(self._n_bins))
        self._archive = path
        return path

    @override
    def __repr__(self) -> str:
        return f"Binning(n_bins={self._n_bins}, n_values={len(self._domain)})"


KeyBinning = Mapping[pb.ColumnReference, Binning]
"""The binning of every join key. All keys of an equivalence group share the same `Binning` object."""

type KeyFrequencies = tuple[np.ndarray, np.ndarray]
"""The distinct (non-NULL) values of a join key and how often each of them occurs, both ordered by value."""


def greedy_bin_selection(keys: Iterable[pb.ColumnReference], *, spec: FactorJoinSpec, database: pb.Database) -> Binning:
    """Partitions the values of an equivalence group of join keys into bins, using GBSA.

    This is the Greedy Bin Selection Algorithm (paper: Algorithm 1, technical report: Algorithm 2 and Appendix B).
    The bins are value sets (not intervals): GBSA groups values that occur similarly often, because the MFV bound of a
    bin is tight if all of its values have about the same frequency.

    All keys of the group share the same bins, which is why the bins are only computed once per group. NULL values are
    not part of any bin, because they never satisfy an equi-join.

    Parameters
    ----------
    keys : Iterable[pb.ColumnReference]
        The join keys of one equivalence group. They must be bound to their (non-aliased) tables.
    spec : FactorJoinSpec
        Provides the binning budget `bins_k` and the `seed` for the randomized parts of the algorithm.
    database : pb.Database
        The database that contains the keys. All value frequencies are computed in the database.

    Returns
    -------
    Binning
        The bins. Every non-NULL value of every key is contained in exactly one bin.

    See Also
    --------
    gbsa : The actual algorithm, operating on the value frequencies
    """
    keys = sorted(keys, key=str)  # fixed order for reproducible results, independent of the input order
    frequencies: list[KeyFrequencies] = []
    for key in keys:
        value_counts = fetch_value_frequencies(key, database=database, exclude_nulls=True)
        values = np.asarray([value for value, _ in value_counts])
        counts = np.asarray([count for _, count in value_counts], dtype=np.int64)
        frequencies.append((values, counts))

    return gbsa(frequencies, n_bins=spec.bins_k, rng=np.random.default_rng(spec.seed))


def gbsa(frequencies: Sequence[KeyFrequencies], *, n_bins: int, rng: np.random.Generator) -> Binning:
    """GBSA on the value frequencies of all keys of one equivalence group.

    The algorithm works as follows (paper text in quotes; everything else fills gaps of the paper, mostly following
    the reference implementation's ``greedy_bucketize``):

    1. Unique keys (every value occurs once, e.g. primary keys) are set aside. They have zero variance in every bin
       and an MFV count of 1, so they cannot guide the binning (reference: ``primary_keys`` are excluded from
       ``greedy_bucketize``).
    2. The remaining keys are processed in "decreasing order based on their domain size". The paper defines the
       domain D(A.id) as "the domain of all unique values" (Sec. 3.1), so the domain size is the number of distinct
       non-NULL values. The reference orders by the number of rows instead. Ties are broken by the input order.
    3. The first key gets "minimal variance bins", obtained by "sorting the value counts and applying equal-depth
       binning over the sorted values": values are ordered by their frequency (ties by value) and cut into contiguous
       chunks of about the same number of rows. A value is never split, so very frequent values can leave fewer bins
       than the budget.
    4. Every further key first assigns its values that do not occur in any bin yet. The paper does not say where they
       go. Like the reference, a value goes to the bin whose mean frequency is closest to its own frequency. Unlike the
       reference, which compares against the mean frequencies of the first key, we use the current key's own mean
       frequency per bin, because the frequencies of different keys are not comparable.
    5. Then the bins with the largest variance of the current key's frequencies are "dichotomized" "into two bins to
       minimize the variance" of the current key: the bin's values present in the key are split at the frequency
       threshold that minimizes the total within-group sum of squares (an exact two-class natural break). Values of
       the bin that do not occur in the current key are assigned to one of the two halves at random (as in the
       reference's ``divide_bin``). Bins without any variance are never split.
    6. Budget: the paper gives half of the bins to the first key and halves the remaining budget for every further
       key, which never uses the second half completely. Following the paper's intent ("using the other half of the
       budget") and the reference, the last key gets the entire remaining budget, and a group with a single (non-
       unique) key uses the entire budget for its equal-depth bins. Each key can use the budget that previous keys
       did not need.
    7. Values that occur only in unique keys (e.g. primary key values that are never referenced) are put into one
       additional bin (as in the reference's ``Bucket_group.bucketize_PK``). They never find a join partner, so this
       bin keeps the bound exact for them. It is the only bin that exceeds the budget.

    Parameters
    ----------
    frequencies : Sequence[KeyFrequencies]
        For every key of the group the distinct values and their counts. Values must be comparable across keys.
    n_bins : int
        The binning budget k.
    rng : np.random.Generator
        Source for the random assignment in step 5.

    Returns
    -------
    Binning
        The bins. Every value of every key is contained in exactly one bin, no bin is empty.
    """
    if n_bins < 1:
        raise ValueError(f"Number of bins must be positive, not {n_bins}")
    if not frequencies or all(len(values) == 0 for values, _ in frequencies):
        return Binning([])

    domain = np.unique(np.concatenate([values for values, _ in frequencies]))
    positions = [np.searchsorted(domain, values) for values, _ in frequencies]
    counts = [np.asarray(key_counts, dtype=np.int64) for _, key_counts in frequencies]

    unique_keys = [i for i, key_counts in enumerate(counts) if np.all(key_counts == 1)]
    binning_keys = [i for i in range(len(frequencies)) if i not in unique_keys]
    if not binning_keys:
        # Only unique keys: their frequencies are all 1, every binning is equally good. We still need to cover their
        # values, so we use the largest one as the "first key" (equal-depth over its values).
        binning_keys = [max(unique_keys, key=lambda i: len(counts[i]))]
        unique_keys = [i for i in unique_keys if i not in binning_keys]
    binning_keys.sort(key=lambda i: -len(counts[i]))  # domain size = #distinct values; stable: ties keep input order

    bin_of = np.full(len(domain), -1, dtype=np.int64)

    first = binning_keys[0]
    first_budget = n_bins if len(binning_keys) == 1 else max(n_bins // 2, 1)
    n_current = _equal_depth_bins(bin_of, positions[first], counts[first], first_budget)

    for i, key in enumerate(binning_keys[1:], start=2):
        key_counts = np.zeros(len(domain), dtype=np.int64)
        key_counts[positions[key]] = counts[key]
        present = key_counts > 0

        _assign_unseen_values(bin_of, key_counts, present, n_current)

        remaining = n_bins - n_current
        n_splits = remaining if i == len(binning_keys) else remaining // 2
        if n_splits > 0:
            n_current = _split_high_variance_bins(bin_of, key_counts, present, n_current, n_splits, rng)

    unassigned = bin_of < 0
    if np.any(unassigned):
        # values that only occur in unique keys
        bin_of[unassigned] = n_current
        n_current += 1

    return Binning._from_sorted_domain(domain, bin_of, n_bins=n_current)


def _equal_depth_bins(bin_of: np.ndarray, positions: np.ndarray, counts: np.ndarray, n_bins: int) -> int:
    """Equal-depth bins over the values of one key, sorted by their frequency. Returns the number of bins created."""
    order = np.lexsort((positions, counts))  # by frequency, ties by value
    sorted_counts = counts[order]
    rows_before = np.cumsum(sorted_counts) - sorted_counts
    raw_bins = (rows_before * n_bins) // int(sorted_counts.sum())

    # A value that has more rows than a bin holds pushes the following values several bins further. Renumber the bins
    # to get contiguous ids.
    _, contiguous_bins = np.unique(raw_bins, return_inverse=True)
    bin_of[positions[order]] = contiguous_bins
    return int(contiguous_bins.max()) + 1


def _assign_unseen_values(bin_of: np.ndarray, key_counts: np.ndarray, present: np.ndarray, n_bins: int) -> None:
    """Puts the key's values that are not in any bin yet into the bin with the closest mean frequency of this key."""
    unseen = present & (bin_of < 0)
    if not np.any(unseen):
        return

    seen = present & (bin_of >= 0)
    n_values = np.bincount(bin_of[seen], minlength=n_bins)
    total_counts = np.bincount(bin_of[seen], weights=key_counts[seen], minlength=n_bins)
    candidates = np.flatnonzero(n_values > 0)
    if len(candidates) == 0:
        # The key shares no value with any previous key. There is no frequency of this key to compare with, so we fall
        # back to all values of the previous keys. The reference always compares against the first key.
        assigned = bin_of >= 0
        n_values = np.bincount(bin_of[assigned], minlength=n_bins)
        candidates = np.flatnonzero(n_values > 0)
        total_counts = n_values.astype(float)  # every bin then has mean frequency 1
    means = total_counts[candidates] / n_values[candidates]

    by_mean = np.argsort(means, kind="stable")
    sorted_means = means[by_mean]
    unseen_counts = key_counts[unseen]
    if len(sorted_means) == 1:
        nearest = np.zeros(len(unseen_counts), dtype=np.int64)
    else:
        upper = np.clip(np.searchsorted(sorted_means, unseen_counts), 1, len(sorted_means) - 1)
        lower = upper - 1
        # ties go to the bin with the smaller mean, like in the reference
        take_upper = (sorted_means[upper] - unseen_counts) < (unseen_counts - sorted_means[lower])
        nearest = np.where(take_upper, upper, lower)
    bin_of[unseen] = candidates[by_mean[nearest]]


def _split_high_variance_bins(
    bin_of: np.ndarray,
    key_counts: np.ndarray,
    present: np.ndarray,
    n_bins: int,
    n_splits: int,
    rng: np.random.Generator,
) -> int:
    """Dichotomizes the `n_splits` bins with the largest variance of the key's frequencies. Returns the new #bins."""
    n_values = np.bincount(bin_of[present], minlength=n_bins)
    sums = np.bincount(bin_of[present], weights=key_counts[present], minlength=n_bins)
    squares = np.bincount(bin_of[present], weights=key_counts[present].astype(float) ** 2, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        variances = np.where(n_values > 0, squares / n_values - (sums / n_values) ** 2, 0.0)

    candidates = np.flatnonzero(variances > 1e-9)  # guard against rounding errors for constant frequencies
    candidates = candidates[np.argsort(-variances[candidates], kind="stable")][:n_splits]  # ties: smaller bin id

    order = np.argsort(bin_of, kind="stable")
    boundaries = np.searchsorted(bin_of[order], np.arange(n_bins + 1))
    for b in candidates:
        members = order[boundaries[b] : boundaries[b + 1]]
        in_key = members[present[members]]
        not_in_key = members[~present[members]]

        in_key = in_key[np.argsort(key_counts[in_key], kind="stable")]
        upper_half = in_key[_best_dichotomy(key_counts[in_key].astype(float)) :]
        upper_absent = not_in_key[rng.integers(0, 2, size=len(not_in_key)) == 1]

        bin_of[upper_half] = n_bins
        bin_of[upper_absent] = n_bins
        n_bins += 1

    return n_bins


def _best_dichotomy(sorted_counts: np.ndarray) -> int:
    """Split position s such that ``sorted_counts[:s]`` and ``sorted_counts[s:]`` have minimal total sum of squares."""
    n = len(sorted_counts)
    prefix = np.cumsum(sorted_counts)
    prefix_sq = np.cumsum(sorted_counts**2)
    split = np.arange(1, n)  # the left part has `split` elements, both parts are non-empty
    left_sse = prefix_sq[split - 1] - prefix[split - 1] ** 2 / split
    right_sum = prefix[-1] - prefix[split - 1]
    right_sse = (prefix_sq[-1] - prefix_sq[split - 1]) - right_sum**2 / (n - split)
    return int(split[np.argmin(left_sse + right_sse)])


def determine_key_bins(
    equivalence_classes: Iterable[Iterable[pb.ColumnReference]], *, spec: FactorJoinSpec, database: pb.Database
) -> KeyBinning:
    """Computes the bins of each key group with GBSA (see `greedy_bin_selection`).

    All keys of a group share the same `Binning` object, which the factor graph relies on to detect keys of the same
    group.

    Parameters
    ----------
    equivalence_classes : Iterable[Iterable[pb.ColumnReference]]
        The key groups, i.e. sets of (non-aliased) join keys whose values are compared with each other.
    spec : FactorJoinSpec
        Provides the number of bins per group and the seed.
    database : pb.Database
        The database that contains the keys.
    """
    binning: KeyBinning = {}

    for eqc in equivalence_classes:
        eqc = list(eqc)
        bins = greedy_bin_selection(eqc, spec=spec, database=database)
        for key in eqc:
            binning[key] = bins

    return binning


def bins_from_schema(schema: pb.db.DatabaseSchema, *, spec: FactorJoinSpec, database: pb.Database) -> KeyBinning:
    """Computes the bins of all key groups of a schema, see `determine_key_bins`.

    The key groups are the join equivalence classes of the schema (`DatabaseSchema.join_equivalence_classes`), i.e.
    primary keys together with all foreign keys that reference them (transitively). This follows the paper, which
    bins the keys that are connected by PK/FK relationships and requires no workload knowledge.
    """
    key_groups = schema.join_equivalence_classes()
    return determine_key_bins(key_groups, spec=spec, database=database)


def calculate_mfvs(
    keys: Sequence[pb.ColumnReference], *, binning: Mapping[pb.ColumnReference, Binning], database: pb.Database
) -> np.ndarray:
    """Computes the most frequent value (MFV) counts of the join keys of one base table, per bin.

    The MFV count of a key in a bin is the number of rows of the most frequent key value among the bin's values
    (paper Sec. 4.1, V*). It bounds how many join partners a single tuple from another table can find in the bin.

    For a single key, this is a 1-D array over the key's bins. For two keys of the same table, the counts are computed
    per cell of the 2-D bin grid instead (as in the reference's ``generate_table_buckets``): for every pair of bins
    (b1, b2), the MFV count of key 1 among the rows whose key 1 falls into b1 *and* whose key 2 falls into b2, and
    likewise for key 2. These 2-D MFVs belong to the 2-D factor of a table that joins over both keys. More than two
    keys are not supported (neither paper nor reference describe n-D MFVs).

    The counts are exact, computed over the entire table. Rows with a NULL key (or a value without a bin) belong to no
    bin resp. cell and are ignored. Bins (or cells) without any rows have an MFV count of 0.

    Parameters
    ----------
    keys : Sequence[pb.ColumnReference]
        One or two join keys of the same (non-aliased) table.
    binning : Mapping[pb.ColumnReference, Binning]
        The binning of each key.
    database : pb.Database
        The database that contains the table.

    Returns
    -------
    np.ndarray
        Array of shape ``(len(keys), n_bins(key 1), ..., n_bins(key m))`` (int64). Entry ``[i, b1, ..., bm]`` is the MFV
        count of key ``i`` in the given bin (1 key) or cell (2 keys). For a single key, this is ``mfvs[0, b]``.
    """
    rows = _binned_key_rows(keys, binning=binning, database=database)
    mfvs = np.zeros((len(keys), *rows.shape), dtype=np.int64)
    if len(rows.counts) == 0:
        return mfvs

    if len(keys) == 1:
        np.maximum.at(mfvs[0], rows.bins[0], rows.counts)
        return mfvs

    # positions of the values in their binning's domain identify the values, independent of their type
    ids1, ids2 = (np.searchsorted(b._domain, values) for b, values in zip(rows.binnings, rows.values))
    bins1, bins2 = rows.bins

    # MFV of key 1 per cell: total rows of each (value 1, bin 2) pair, maximized over the values of each cell
    _max_per_cell(mfvs[0], value_ids=ids1, value_bins=bins1, other_bins=bins2, counts=rows.counts, transpose=False)
    _max_per_cell(mfvs[1], value_ids=ids2, value_bins=bins2, other_bins=bins1, counts=rows.counts, transpose=True)
    return mfvs


def calculate_bin_counts(
    keys: Sequence[pb.ColumnReference], *, binning: Mapping[pb.ColumnReference, Binning], database: pb.Database
) -> np.ndarray:
    """Computes the exact number of rows of a base table per bin of its join keys.

    This is the unfiltered key distribution of the table (the factor of Lemma 1 without filter predicates), in absolute
    numbers. For two keys of the same table, the rows are counted per cell of the 2-D bin grid.

    Rows with a NULL key (or a value without a bin) belong to no bin resp. cell and are not counted. Therefore, the
    counts sum to the number of rows whose keys are all non-NULL.

    Parameters
    ----------
    keys : Sequence[pb.ColumnReference]
        One or two join keys of the same (non-aliased) table.
    binning : Mapping[pb.ColumnReference, Binning]
        The binning of each key.
    database : pb.Database
        The database that contains the table.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_bins(key 1), ..., n_bins(key m))`` (int64) with the number of rows per bin resp. cell.
    """
    rows = _binned_key_rows(keys, binning=binning, database=database)
    bin_counts = np.zeros(rows.shape, dtype=np.int64)
    np.add.at(bin_counts, tuple(rows.bins), rows.counts)
    return bin_counts


@dataclass(frozen=True)
class _BinnedKeyRows:
    """The distinct value combinations of one or two keys of a table, with their bins and row counts.

    Only combinations where every key has a bin are contained (i.e. no NULLs and no values outside of the domain).
    """

    binnings: list[Binning]
    values: list[np.ndarray]
    """Per key the values of each combination (converted to the dtype of the key's binning)."""
    bins: list[np.ndarray]
    """Per key the bin of each combination (int64)."""
    counts: np.ndarray
    """The number of rows of each combination (int64)."""

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(b) for b in self.binnings)


def _binned_key_rows(
    keys: Sequence[pb.ColumnReference], *, binning: Mapping[pb.ColumnReference, Binning], database: pb.Database
) -> _BinnedKeyRows:
    """Fetches the frequency of every (non-NULL) value combination of the keys of one table and bins it."""
    if not keys or len(keys) > 2:
        raise ValueError(f"Bin statistics can only be computed for one or two keys, not {len(keys)}")
    if len(set(keys)) != len(keys):
        raise ValueError(f"Keys must be distinct: {keys}")
    for key in keys:
        if not pb.ColumnReference.assert_bound(key):
            raise pb.UnboundColumnError(key)
    table = keys[0].table
    if table is None or any(key.table != table for key in keys):
        raise ValueError(f"All keys must belong to the same table: {keys}")
    binnings = [binning[key] for key in keys]

    if len(keys) == 1:
        result_set = fetch_value_frequencies(keys[0], database=database, exclude_nulls=True)
    else:
        select_clause = pb.qal.Select(
            [pb.qal.Projection.column(key) for key in keys] + [pb.qal.Projection.count_star("freq")]
        )
        from_clause = pb.qal.From.create_for(table)
        where_clause = pb.qal.Where(
            pb.qal.CompoundPredicate.create_and([pb.qal.as_predicate(key, "IS NOT NULL") for key in keys])
        )
        group_clause = pb.qal.GroupBy.create_for(keys)
        sql = pb.qal.as_query(select_clause, from_clause, where_clause, group_clause)
        result_set = database.execute_query(sql, raw=True)

    if not result_set:
        empty = [np.zeros(0, dtype=np.int64) for _ in keys]
        return _BinnedKeyRows(binnings, [b._domain[:0] for b in binnings], empty, np.zeros(0, dtype=np.int64))

    values = [[row[i] for row in result_set] for i in range(len(keys))]
    counts = np.asarray([row[-1] for row in result_set], dtype=np.int64)
    bins = [b.bins_of(v).astype(np.int64) for b, v in zip(binnings, values)]
    in_bin = np.logical_and.reduce([key_bins != Binning.NO_BIN for key_bins in bins])
    return _BinnedKeyRows(
        binnings,
        [np.asarray(v, dtype=b._domain.dtype)[in_bin] for b, v in zip(binnings, values)],
        [key_bins[in_bin] for key_bins in bins],
        counts[in_bin],
    )


def _max_per_cell(
    target: np.ndarray,
    *,
    value_ids: np.ndarray,
    value_bins: np.ndarray,
    other_bins: np.ndarray,
    counts: np.ndarray,
    transpose: bool,
) -> None:
    """Writes the MFV count of one key per 2-D cell into `target` (shape: bins of key 1 x bins of key 2).

    The rows are given by the key's value (as an id), its bin, the bin of the other key and their count. If `transpose`
    is set, the key is the second key of the table, i.e. its bins index the second axis of `target`.
    """
    pairs, inverse = np.unique(np.stack([value_ids, other_bins]), axis=1, return_inverse=True)
    pair_counts = np.bincount(inverse.ravel(), weights=counts, minlength=pairs.shape[1]).astype(np.int64)
    # every value belongs to exactly one bin, so the bin of a (value, other bin) pair is the bin of any of its rows
    pair_bins = np.empty(pairs.shape[1], dtype=np.int64)
    pair_bins[inverse.ravel()] = value_bins
    rows, cols = (pairs[1], pair_bins) if transpose else (pair_bins, pairs[1])
    np.maximum.at(target, (rows, cols), pair_counts)


class KeyStatistics:
    """The offline statistics of the join keys: their binning and the 1-D MFV counts of each key.

    The paper keeps one MFV array per join key (Sec. 4.1: "MFV counts V* for all bins of each join-key"), which is
    also what the factor graph uses for 2-D factors (decided 2026-12-04). All MFVs are computed up front by `compute`,
    so that the estimation (online phase) never accesses the database for statistics.

    Parameters
    ----------
    binning : KeyBinning
        The binning of all join keys.
    mfvs : Mapping[pb.ColumnReference, np.ndarray]
        The 1-D MFV counts of the (non-aliased) keys, i.e. ``calculate_mfvs([key], ...)[0]``. Every key must have a
        binning, but not every binned key needs MFVs (see `compute`).
    """

    @staticmethod
    def compute(
        binning: KeyBinning,
        *,
        database: pb.Database,
        workload: pb.Workload | None = None,
        verbose: bool | pb.util.Logger = False,
    ) -> KeyStatistics:
        """Computes the MFV counts of the join keys.

        Without a `workload`, the MFVs of every key of the `binning` (i.e. of all key groups of the schema) are
        computed. With a workload, only the keys that the workload joins on are considered. Queries that join on other
        keys cannot be estimated with the resulting statistics.
        """
        log = wrap_logger(verbose)
        if workload is None:
            keys = set(binning)
        else:
            joined = {
                column.drop_table_alias()
                for query in workload.queries()
                for join in query.joins()
                for column in join.columns()
            }
            keys = {key for key in joined if key in binning}

        mfvs: dict[pb.ColumnReference, np.ndarray] = {}
        for key in sorted(keys, key=str):
            start = time.perf_counter()
            mfvs[key] = calculate_mfvs([key], binning=binning, database=database)[0]
            log(f"Computed MFVs of {key} in {time.perf_counter() - start:.1f} s")
        return KeyStatistics(binning, mfvs)

    def __init__(self, binning: KeyBinning, mfvs: Mapping[pb.ColumnReference, np.ndarray]) -> None:
        self._binning = dict(binning)
        self._mfvs: dict[pb.ColumnReference, np.ndarray] = {}
        for key, key_mfvs in mfvs.items():
            key_binning = self._binning.get(key)
            if key_binning is None:
                raise ValueError(f"MFVs given for key {key} without a binning")
            if key_mfvs.shape != (key_binning.n_bins,):
                raise ValueError(f"MFVs of key {key} have shape {key_mfvs.shape}, expected ({key_binning.n_bins},)")
            self._mfvs[key] = key_mfvs

    @staticmethod
    def from_json(json_data: dict[str, Any]) -> KeyStatistics:
        """Re-creates the statistics from their JSON representation (see `__json__`), loading the linked binnings."""
        binning: dict[pb.ColumnReference, Binning] = {}
        for group in json_data["key_groups"]:
            group_binning = Binning.from_json(group["binning"])
            for key in group["keys"]:
                binning[pb.parser.load_column_json(key)] = group_binning
        mfvs = {
            pb.parser.load_column_json(entry["key"]): np.asarray(entry["mfvs"], dtype=np.int64)
            for entry in json_data["mfvs"]
        }
        return KeyStatistics(binning, mfvs)

    @property
    def binning(self) -> KeyBinning:
        return self._binning

    def key_groups(self) -> list[tuple[list[pb.ColumnReference], Binning]]:
        """The keys that share a binning (i.e. the key groups), each with their binning. Keys are sorted by name."""
        groups: dict[int, tuple[list[pb.ColumnReference], Binning]] = {}
        for key in sorted(self._binning, key=str):
            key_binning = self._binning[key]
            groups.setdefault(id(key_binning), ([], key_binning))[0].append(key)
        return list(groups.values())

    def store_binnings(self, directory: Path | str) -> None:
        """Stores the binning of every key group as ``group-<i>.npz`` in `directory` (see `Binning.store`).

        This is required before the statistics (or anything that links the binnings, e.g. BayesCard networks with
        `BinningDiscretizer` keys) can be serialized to JSON.
        """
        directory = Path(directory)
        for i, (_, group_binning) in enumerate(self.key_groups()):
            group_binning.store(directory / f"group-{i:03d}.npz")

    def __json__(self) -> pb.util.jsondict:
        """Key groups with links to their binnings (see `store_binnings`) and the MFVs of all keys (inline)."""
        return {
            "key_groups": [{"keys": keys, "binning": group_binning} for keys, group_binning in self.key_groups()],
            "mfvs": [{"key": key, "mfvs": self._mfvs[key].tolist()} for key in sorted(self._mfvs, key=str)],
        }

    def binning_of(self, key: pb.ColumnReference) -> Binning | None:
        """The binning of a (possibly aliased) key, or *None* if the key is not part of any key group."""
        return self._binning.get(key.drop_table_alias())

    def mfvs(self, key: pb.ColumnReference) -> np.ndarray:
        """The MFV count of a (possibly aliased) key in each of its bins (shape ``(n_bins,)``)."""
        mfvs = self._mfvs.get(key.drop_table_alias())
        if mfvs is None:
            raise KeyError(f"No MFV statistics for key {key.drop_table_alias()}")
        return mfvs
