import pytest

from maze_rl.evaluate import calibration_metrics, wilson_interval


def test_calibration_includes_zero_and_one_probabilities():
    assert calibration_metrics([0, 1], [0, 1]) == {"brier": 0, "ece": 0}
    assert calibration_metrics([1, 0], [0, 1]) == {"brier": 1, "ece": 1}
    assert calibration_metrics([.5, .5], [1, 0])["brier"] == .25


def test_wilson_interval_has_uncertainty_even_for_perfect_sample():
    low, high = wilson_interval(10, 10)
    assert 0 < low < 1 and high == pytest.approx(1)
