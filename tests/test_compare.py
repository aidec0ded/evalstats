import numpy as np
import pytest

from evalstats.compare import bootstrap_ci, mcnemar_p, paired_bootstrap_ci, paired_permutation_p
from evalstats.means import mean_se

A = [1, 1, 0, 1, 1, 0, 1, 1]
B = [1, 0, 0, 1, 1, 0, 0, 1]


def test_bootstrap_ci_agrees_with_standard_error() -> None:
    scores = np.random.default_rng(0).normal(size=500)
    mean, se = mean_se(scores)
    lo, hi = bootstrap_ci(scores)
    assert lo == pytest.approx(mean - 1.96 * se, abs=0.01)
    assert hi == pytest.approx(mean + 1.96 * se, abs=0.01)


def test_small_eval_cannot_rule_out_zero() -> None:
    gap, (lo, hi) = paired_bootstrap_ci(A, B)
    assert gap == 0.25
    assert lo <= 0 < hi


def test_same_pattern_on_more_items_rules_out_zero() -> None:
    gap, (lo, _) = paired_bootstrap_ci(A * 10, B * 10)
    assert gap == 0.25
    assert lo > 0


def test_clustering_ignores_repeated_evidence() -> None:
    prompts = list(range(8)) * 10  # 8 prompts, each with 10 identical results
    _, clustered_range = paired_bootstrap_ci(A * 10, B * 10, clusters=prompts)
    _, small_eval_range = paired_bootstrap_ci(A, B)
    assert clustered_range == pytest.approx(small_eval_range)


def test_mismatched_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="same items"):
        paired_bootstrap_ci([1, 0, 1], [1])
    with pytest.raises(ValueError, match="one label per item"):
        bootstrap_ci([1, 0, 1], clusters=["p1", "p2"])


def test_small_gap_could_easily_be_luck() -> None:
    assert paired_permutation_p(A, B) == pytest.approx(0.5, abs=0.02)
    assert mcnemar_p(A, B) == pytest.approx(0.5)


def test_same_pattern_on_more_items_is_unlikely_to_be_luck() -> None:
    assert paired_permutation_p(A * 10, B * 10) < 0.001
    assert mcnemar_p(A * 10, B * 10) < 0.001


def test_both_tests_agree_on_pass_fail_results() -> None:
    # 200 stories: only A passes 17, only B passes 9, and they match on the rest.
    a = [1] * 17 + [0] * 9 + [1] * 174
    b = [0] * 17 + [1] * 9 + [1] * 174
    assert paired_permutation_p(a, b) == pytest.approx(mcnemar_p(a, b), abs=0.02)


def test_identical_results_give_no_evidence() -> None:
    assert paired_permutation_p(A, A) == 1
    assert mcnemar_p(A, A) == 1


def test_mcnemar_rejects_ratings() -> None:
    with pytest.raises(ValueError, match="pass/fail"):
        mcnemar_p([1, 3, 5], [2, 3, 4])
