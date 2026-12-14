import pytest
import torch

from maze_rl.env import MazeSpec
from maze_rl.noul_calibration import failure_average_precision, fit_noul_head, fresh_cohorts, summarize


def test_failure_pr_auc_handles_tied_scores_and_constant_baseline():
    success = [True, False, True, False]
    assert failure_average_precision(success, [0.7, 0.2, 0.2, 0.4]) == pytest.approx(7 / 12)
    assert failure_average_precision(success, [0.75] * 4) == pytest.approx(0.5)
    assert failure_average_precision([True, True], [0.1, 0.9]) is None


def test_new_cohorts_are_balanced_and_exclude_canonical_map_groups():
    existing = MazeSpec(4, (), (0, 0), (3, 2)).group_key()
    cohorts = fresh_cohorts([4, 8], 8, {existing}, 0.25)
    groups = []
    for specs in cohorts.values():
        assert sorted(s.size for s in specs) == [4] * 8 + [8] * 8
        groups.extend(s.group_key() for s in specs)
    assert len(groups) == len(set(groups)) and existing not in groups


def test_refit_head_learns_from_complete_success_and_failure_labels():
    features = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
    labels = [False, False, True, True]
    weight, bias = fit_noul_head(features, labels, l2=0.01)
    prediction = (torch.tensor([[-1.5], [1.5]], dtype=torch.float64) @ weight + bias).sigmoid()
    assert prediction[0] < 0.2 < 0.8 < prediction[1]


def test_size_baseline_uses_calibration_labels_and_not_test_outcomes():
    calibration = [{"size": 4, "success": True}, {"size": 16, "success": False},
                   {"size": 16, "success": True}]
    test = [{"group": str(size), "size": size, "success": success,
             "original": 0.5, "constant": 0.5, "refit": 0.5}
            for size, success in [(4, False), (16, True)]]
    summary = summarize({17: {"calibration": calibration, "test": test}})
    assert summary["calibration_success_rate_by_seed_and_size"] == {17: {4: 1.0, 16: 0.5}}
    assert summary["metrics"]["size_constant"]["brier"] == pytest.approx(0.625)
    assert summary["metrics"]["size_constant"]["failure_pr_auc"] == pytest.approx(0.5)
