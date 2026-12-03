"""Progressive sampling (paper Algorithm 1, reference ``Bayescard_BN.progressive_sampling`` / ``get_condition``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import postbound as pb

from ._core import BayesCardSpec

if TYPE_CHECKING:
    from ._bn import BayesNetwork, Evidence

_HARD_SAMPLE_SMOOTHING = 1e-7
"""Reference: ``probs += 1e-7`` before drawing per-sample values with ``hard_sample=True``."""


def progressive_sampling(
    network: BayesNetwork,
    evidence: Evidence | None = None,
    *,
    spec: BayesCardSpec | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimates |T| * P(evidence) by progressive sampling.

    The nodes are visited in topological order. For each node, the distribution of its codes is conditioned on the
    already sampled parent codes and weighted by the node's evidence (restricted to the query region). The probability
    mass of that region is the node's contribution to the estimate, and the node's codes are then drawn from the
    renormalized region. Two variants are supported (`spec.hard_sample`):

    - *False*: the paper's Algorithm 1, implemented as written. The conditional distributions of all samples are
      averaged *before* they are restricted to the query region (line 5). The estimate is the product of the averaged
      region masses (line 6), and all samples draw the node's codes from the renormalized averaged region (lines 7-8).
    - *True* (default): every sample keeps its own path. It draws the node's code from its own restricted conditional
      distribution, and the estimate is the average product of the per-sample region masses (sequential importance
      sampling, as in Naru). This estimator is unbiased. It is not the paper's algorithm.

    .. warning::

        Algorithm 1 is biased whenever constrained nodes lie on different branches below a common ancestor, e.g. two
        constrained children of the same parent (whether the parent is constrained or not). The paper factorizes P(Q) as the product of
        P(T_i in R_i | Par(T_i) in R(Par(T_i))), which ignores that a constrained sibling also changes the distribution
        of the shared parent. Siblings are therefore treated as if their predicates were independent. On chains,
        Algorithm 1 is consistent. We keep this behaviour on purpose, because it is a property of the paper's method,
        not of our implementation. Measured on synthetic three-node networks: up to +48% / -13% bias for constrained
        siblings, unbiased on chains; on Stats-CEB up to -54% against exact inference.

    The reference's default mode (``hard_sample=False`` in ``Bayescard_BN.get_condition``) is neither of the two: it
    normalizes every sample's restricted distribution before averaging and keeps per-sample products. That mode is
    biased on chains instead (whenever a constrained node has a constrained ancestor) and is not reproduced.

    Parameters
    ----------
    network : BayesNetwork
        The network to sample from.
    evidence : Evidence | None
        Weight vectors for the constrained columns (see `Predicate2EvidenceWalker`).
    spec : BayesCardSpec | None
        Provides the sampling parameters. Defaults to `BayesCardSpec.default()`.

        - `n_inference_samples`: number of samples drawn in parallel.
        - `hard_sample`: the variant, see above.
        - `seed`: used to create the generator if no `rng` is given.
    rng : np.random.Generator | None
        Source of randomness, e.g. to share a generator across multiple calls. If omitted, a new generator is created
        from `spec.seed`.

    Returns
    -------
    float
        The cardinality estimate.

    Notes
    -----
    Unlike the reference, we only sample the ancestral closure of the constrained nodes (the paper's graph reduction).
    All other nodes are not constrained and have no constrained descendants. They would contribute a factor of 1 to
    the estimate and never influence the samples of constrained nodes, so skipping them does not change the
    distribution of the estimate.
    """
    spec = spec or BayesCardSpec.default()
    rng = rng or np.random.default_rng(spec.seed)
    evidence = dict(evidence or {})
    for column in evidence:
        if column not in network.columns:
            raise KeyError(f"Column {column} is not part of the network for {network.table}")

    relevant = network.ancestral_closure(evidence)
    if not relevant:
        return float(network.n_rows)

    sampler = _sample_per_path if spec.hard_sample else _sample_algorithm1
    probability = sampler(network, relevant, evidence, n_samples=spec.n_inference_samples, rng=rng)
    return float(network.n_rows * probability)


def _sample_algorithm1(
    network: BayesNetwork,
    relevant: Sequence[pb.ColumnReference],
    evidence: Evidence,
    *,
    n_samples: int,
    rng: np.random.Generator,
) -> float:
    """Paper Algorithm 1: shared, averaged distributions and the product of the averaged region masses.

    Biased for constrained siblings, exactly like the paper's algorithm (see `progressive_sampling`).
    """
    samples: dict = {}
    probability = 1.0
    for column in relevant:
        node = network.node(column)
        weights = evidence.get(column)

        if node.parents:
            # Line 5: average the (unnormalized) conditional distributions over the parent samples, shape (k,).
            averaged = node.cpt[tuple(samples[parent] for parent in node.parents)].mean(axis=0)
        else:
            averaged = node.cpt
        region = averaged if weights is None else averaged * weights

        mass = region.sum()  # line 6
        if mass <= 0:
            return 0.0
        probability *= mass
        samples[column] = rng.choice(node.cardinality, size=n_samples, p=region / mass)  # lines 7-8

    return probability


def _sample_per_path(
    network: BayesNetwork,
    relevant: Sequence[pb.ColumnReference],
    evidence: Evidence,
    *,
    n_samples: int,
    rng: np.random.Generator,
) -> float:
    """Per-sample paths (reference ``hard_sample=True``): the average product of the per-sample region masses."""
    samples: dict = {}
    probabilities = np.ones(n_samples, dtype=float)
    for column in relevant:
        node = network.node(column)
        weights = evidence.get(column)

        if not node.parents:
            # The root's distribution is the same for all samples, so its codes can be drawn in one go.
            region = node.cpt if weights is None else node.cpt * weights
            mass = region.sum()
            if mass <= 0:
                return 0.0
            probabilities *= mass
            samples[column] = rng.choice(node.cardinality, size=n_samples, p=region / mass)
            continue

        # Conditional distribution of every sample, given its sampled parent codes: shape (n_samples, k).
        conditionals = node.cpt[tuple(samples[parent] for parent in node.parents)]
        region = conditionals if weights is None else conditionals * weights
        mass = region.sum(axis=1)
        probabilities *= mass

        normalized = np.divide(region, mass[:, None], out=np.zeros_like(region), where=mass[:, None] > 0)
        samples[column] = _draw_per_sample(normalized, rng=rng)

    return float(probabilities.mean())


def _draw_per_sample(normalized: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Draws one code per row of `normalized` (inverse CDF sampling, vectorized over all samples)."""
    # The reference adds 1e-7 to every entry, such that samples whose region is empty can still draw a code. Those
    # samples already have probability 0 and their codes do not matter, so we only smooth them (and keep the other
    # samples exactly within the query region).
    empty = normalized.sum(axis=1) <= 0
    if np.any(empty):
        normalized = normalized.copy()
        normalized[empty] = _HARD_SAMPLE_SMOOTHING
        normalized[empty] /= normalized[empty].sum(axis=1, keepdims=True)

    cdf = np.cumsum(normalized, axis=1)
    draws = rng.random(normalized.shape[0]) * cdf[:, -1]
    codes = (draws[:, None] >= cdf).sum(axis=1)
    return np.minimum(codes, normalized.shape[1] - 1)
