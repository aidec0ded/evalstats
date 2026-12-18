import numpy as np
import pytest

from evalstats.compare import bootstrap_ci, paired_bootstrap_ci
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
