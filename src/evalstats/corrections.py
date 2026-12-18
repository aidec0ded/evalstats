"""Adjust p-values when you run several tests at once."""

import numpy as np
from numpy.typing import ArrayLike


def holm(pvalues: ArrayLike) -> list[float]:
    """Holm-adjusted p-values, in the same order as the input."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    multipliers = np.arange(len(p), 0, -1)  # smallest p times n, the next times n - 1, ...
    stepped = np.maximum.accumulate(p[order] * multipliers)  # never lower than the one before
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(stepped, 1)
    return [float(value) for value in adjusted]
