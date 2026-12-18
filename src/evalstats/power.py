"""How many items does an eval need?"""

from math import ceil
from statistics import NormalDist


def n_for_paired_diff(delta: float, sd_diff: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items needed to detect a true mean difference of delta between paired scores."""
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return ceil((z * sd_diff / delta) ** 2)
