"""Means with standard errors, plain and clustered."""

import numpy as np
from numpy.typing import ArrayLike


def mean_se(scores: ArrayLike) -> tuple[float, float]:
    """Mean of the scores and its standard error."""
    s = np.asarray(scores, dtype=float)
    return float(s.mean()), float(s.std(ddof=1) / np.sqrt(len(s)))


def clustered_se(scores: ArrayLike, clusters: ArrayLike) -> float:
    """Cluster-robust SE of the mean: residuals summed within each cluster."""
    s = np.asarray(scores, dtype=float)
    c = np.asarray(clusters)
    resid = s - s.mean()
    sums = np.array([resid[c == k].sum() for k in np.unique(c)])
    return float(np.sqrt((sums**2).sum()) / len(s))
