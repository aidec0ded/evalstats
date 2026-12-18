"""Do two raters give the same labels to the same items?"""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Labels = NDArray[Any]


def _same_items(r1: ArrayLike, r2: ArrayLike) -> tuple[Labels, Labels]:
    x, y = np.asarray(r1), np.asarray(r2)
    if len(x) != len(y):
        raise ValueError("both raters must have one label each for the same items")
    return x, y


def _pass_fail(human: ArrayLike, judged: ArrayLike) -> tuple[Labels, Labels]:
    h, j = _same_items(human, judged)
    if not (np.isin(h, [0, 1]).all() and np.isin(j, [0, 1]).all()):
        raise ValueError("judge rates need pass/fail labels: 0 or 1, or True or False")
    return h.astype(bool), j.astype(bool)


def _bootstrap_range(
    stat: Callable[[Labels, Labels], float],
    x: Labels,
    y: Labels,
    clusters: ArrayLike | None,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap CI for any two-rater statistic, resampling whole clusters."""
    c = np.arange(len(x)) if clusters is None else np.asarray(clusters)
    if len(c) != len(x):
        raise ValueError("clusters must have one label per item")
    groups = [np.flatnonzero(c == k) for k in np.unique(c)]
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        drawn: list[int] = rng.integers(0, len(groups), size=len(groups)).tolist()
        items = np.concatenate([groups[g] for g in drawn])
        values.append(stat(x[items], y[items]))
    lo, hi = np.nanquantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _kappa(x: Labels, y: Labels) -> float:
    agreement = float((x == y).mean())
    chance = sum(float((x == k).mean() * (y == k).mean()) for k in np.union1d(x, y))
    return (agreement - chance) / (1 - chance) if chance < 1 else float("nan")


def _true_pass(human: Labels, judged: Labels) -> float:
    return float(judged[human].mean()) if human.any() else float("nan")


def _true_fail(human: Labels, judged: Labels) -> float:
    return _true_pass(~human, ~judged)


def cohen_kappa(r1: ArrayLike, r2: ArrayLike) -> float:
    """Agreement between two raters beyond chance: 1 is perfect, 0 is chance level."""
    return _kappa(*_same_items(r1, r2))


def cohen_kappa_ci(
    r1: ArrayLike,
    r2: ArrayLike,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: ArrayLike | None = None,
) -> tuple[float, float]:
    """Range for Cohen's kappa."""
    x, y = _same_items(r1, r2)
    return _bootstrap_range(_kappa, x, y, clusters, n_boot, alpha, seed)


def judge_rates(human: ArrayLike, judged: ArrayLike) -> tuple[float, float]:
    """Share of human passes the judge passed, and of human fails the judge failed."""
    h, j = _pass_fail(human, judged)
    return _true_pass(h, j), _true_fail(h, j)


def judge_rates_ci(
    human: ArrayLike,
    judged: ArrayLike,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: ArrayLike | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Ranges for the true-pass rate and the true-fail rate."""
    h, j = _pass_fail(human, judged)
    return (
        _bootstrap_range(_true_pass, h, j, clusters, n_boot, alpha, seed),
        _bootstrap_range(_true_fail, h, j, clusters, n_boot, alpha, seed),
    )
