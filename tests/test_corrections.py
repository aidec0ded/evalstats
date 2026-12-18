import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from evalstats.corrections import holm


def test_holm_matches_statsmodels() -> None:
    pvalues = np.random.default_rng(0).uniform(0, 0.2, size=14)
    expected = multipletests(pvalues, method="holm")[1]
    assert holm(pvalues) == pytest.approx(list(expected))


def test_one_lucky_result_in_14_does_not_survive() -> None:
    assert holm([0.03] + [0.5] * 13)[0] == pytest.approx(0.42)


def test_results_keep_their_original_order() -> None:
    assert holm([0.04, 0.001, 0.03]) == pytest.approx([0.06, 0.003, 0.06])


def test_a_single_test_is_unchanged() -> None:
    assert holm([0.03]) == pytest.approx([0.03])


def test_holm_keeps_false_alarms_near_5_percent() -> None:
    rng = np.random.default_rng(0)
    evals = rng.uniform(size=(2000, 14))  # 14 tests per eval, with no real differences
    uncorrected = np.mean([min(p) < 0.05 for p in evals])
    corrected = np.mean([min(holm(p)) < 0.05 for p in evals])
    assert uncorrected == pytest.approx(0.51, abs=0.04)
    assert corrected == pytest.approx(0.05, abs=0.02)
