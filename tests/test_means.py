import numpy as np
import pytest

from evalstats.means import clustered_se, mean_se


def test_mean_se_matches_hand_calculation() -> None:
    mean, se = mean_se([1, 1, 0, 1, 1, 0, 1, 1])
    assert mean == 0.75
    assert se == pytest.approx(0.1637, abs=0.0001)


def test_one_item_per_cluster_is_close_to_plain_se() -> None:
    scores = np.random.default_rng(0).integers(0, 2, size=200)
    _, plain = mean_se(scores)
    clustered = clustered_se(scores, clusters=np.arange(200))
    assert clustered == pytest.approx(plain, rel=0.01)


def test_identical_items_in_a_cluster_give_a_much_larger_se() -> None:
    story_scores = np.random.default_rng(0).integers(0, 2, size=20)
    scores = np.repeat(story_scores, 14)  # 20 stories, 14 identical verdicts each
    stories = np.repeat(np.arange(20), 14)
    _, plain = mean_se(scores)
    assert clustered_se(scores, stories) > 3 * plain
