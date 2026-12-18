import numpy as np
import pytest

from evalstats.compare import paired_permutation_p
from evalstats.power import n_for_paired_diff


def share_detected(true_gap: float, n: int, n_evals: int = 1000) -> float:
    """Run many fake evals with a known gap. How often does the test find it?"""
    rng = np.random.default_rng(0)
    found = 0
    for i in range(n_evals):
        difficulty = rng.normal(size=n)  # some items are easier for both systems
        a = difficulty + true_gap + rng.normal(scale=np.sqrt(0.5), size=n)
        b = difficulty + rng.normal(scale=np.sqrt(0.5), size=n)  # a - b varies with sd 1
        found += paired_permutation_p(a, b, n_perm=1000, seed=i) < 0.05
    return found / n_evals


def test_matches_worked_example() -> None:
    assert n_for_paired_diff(delta=0.04, sd_diff=0.36) == 636


def test_half_the_gap_needs_four_times_the_items() -> None:
    big, small = n_for_paired_diff(0.04, 0.36), n_for_paired_diff(0.02, 0.36)
    assert small == pytest.approx(4 * big, rel=0.01)


def test_suggested_size_finds_a_real_gap_about_80_percent_of_the_time() -> None:
    n = n_for_paired_diff(delta=0.3, sd_diff=1)
    assert share_detected(true_gap=0.3, n=n) == pytest.approx(0.8, abs=0.04)


def test_no_gap_gives_a_false_alarm_about_5_percent_of_the_time() -> None:
    assert share_detected(true_gap=0, n=88) == pytest.approx(0.05, abs=0.02)
