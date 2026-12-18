"""Compare two systems scored on the same items."""

from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike
from statsmodels.stats.contingency_tables import mcnemar  # pyright: ignore  (no type information)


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


def paired_permutation_p(a: ArrayLike, b: ArrayLike, n_perm: int = 10_000, seed: int = 0) -> float:
    """How often a gap this big would appear by luck if a and b were equally good."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(x) != len(y):
        raise ValueError("a and b must have one score each for the same items")
    d = x - y
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + (null >= abs(d.mean())).sum()) / (1 + n_perm))


def mcnemar_p(a: ArrayLike, b: ArrayLike) -> float:
    """The same question for pass/fail results, using McNemar's exact test."""
    x, y = np.asarray(a), np.asarray(b)
    if len(x) != len(y):
        raise ValueError("a and b must have one score each for the same items")
    if not (np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all()):
        raise ValueError("mcnemar_p needs pass/fail results: 0 or 1, or True or False")
    x, y = x.astype(bool), y.astype(bool)
    table = [[(x & y).sum(), (x & ~y).sum()], [(~x & y).sum(), (~x & ~y).sum()]]
    result = cast(Any, mcnemar(table, exact=True))
    return float(result.pvalue)
