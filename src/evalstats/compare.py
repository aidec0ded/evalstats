"""Compare two systems scored on the same items."""

import numpy as np
from numpy.typing import ArrayLike


def _bootstrap_range(
    values: ArrayLike, clusters: ArrayLike | None, n_boot: int, alpha: float, seed: int
) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean, resampling whole clusters."""
    v = np.asarray(values, dtype=float)
    # With no clusters given, every item is its own cluster.
    c = np.arange(len(v)) if clusters is None else np.asarray(clusters)
    if len(c) != len(v):
        raise ValueError("clusters must have one label per item")
    _, labels = np.unique(c, return_inverse=True)
    sums = np.bincount(labels, weights=v)
    sizes = np.bincount(labels)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bootstrap_ci(
    scores: ArrayLike,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: ArrayLike | None = None,
) -> tuple[float, float]:
    """Range for one system's mean score."""
    return _bootstrap_range(scores, clusters, n_boot, alpha, seed)


def paired_bootstrap_ci(
    a: ArrayLike,
    b: ArrayLike,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: ArrayLike | None = None,
) -> tuple[float, tuple[float, float]]:
    """Mean of a - b, with its range. Both lists must cover the same items in order."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(x) != len(y):
        raise ValueError("a and b must have one score each for the same items")
    diffs = x - y
    return float(diffs.mean()), _bootstrap_range(diffs, clusters, n_boot, alpha, seed)
