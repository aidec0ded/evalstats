import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from evalstats.agreement import cohen_kappa, cohen_kappa_ci, judge_rates, judge_rates_ci

# 100 stories: humans pass 20 and fail 80.
HUMAN = [1] * 20 + [0] * 80
FAILS_EVERYTHING = [0] * 100
USEFUL_JUDGE = [1] * 16 + [0] * 4 + [1] * 12 + [0] * 68


def test_kappa_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    r1 = rng.integers(1, 6, size=200)
    r2 = np.where(rng.random(200) < 0.6, r1, rng.integers(1, 6, size=200))
    assert cohen_kappa(r1, r2) == pytest.approx(cohen_kappa_score(r1, r2))


def test_high_agreement_can_still_be_chance_level() -> None:
    balanced = cohen_kappa([1] * 50 + [0] * 50, [1] * 45 + [0] * 50 + [1] * 5)
    lopsided = cohen_kappa([1] * 95 + [0] * 5, [1] * 90 + [0] * 5 + [1] * 5)
    assert balanced == pytest.approx(0.8)  # agree on 90 of 100
    assert lopsided == pytest.approx(-0.0526, abs=0.0001)  # also agree on 90 of 100


def test_judge_rates_expose_a_judge_that_fails_everything() -> None:
    assert judge_rates(HUMAN, FAILS_EVERYTHING) == (0, 1)
    assert judge_rates(HUMAN, USEFUL_JUDGE) == pytest.approx((0.8, 0.85))


def test_ranges_contain_the_measured_values() -> None:
    lo, hi = cohen_kappa_ci(HUMAN, USEFUL_JUDGE, n_boot=1000)
    assert lo < cohen_kappa(HUMAN, USEFUL_JUDGE) < hi
    (pass_lo, pass_hi), (fail_lo, fail_hi) = judge_rates_ci(HUMAN, USEFUL_JUDGE, n_boot=1000)
    assert pass_lo < 0.8 < pass_hi
    assert fail_lo < 0.85 < fail_hi


def test_clustering_ignores_repeated_evidence() -> None:
    stories = list(range(100)) * 5  # 100 stories, each with 5 identical results
    clustered = cohen_kappa_ci(HUMAN * 5, USEFUL_JUDGE * 5, n_boot=1000, clusters=stories)
    assert clustered == pytest.approx(cohen_kappa_ci(HUMAN, USEFUL_JUDGE, n_boot=1000))


def test_bad_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="same items"):
        cohen_kappa([1, 0, 1], [1, 0])
    with pytest.raises(ValueError, match="pass/fail"):
        judge_rates([1, 3, 5], [2, 3, 4])
