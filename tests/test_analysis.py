import pytest

from maze_rl.analysis import failure_summary, paired_bootstrap, validate_pairing


def test_paired_hierarchical_bootstrap_retains_exact_constant_difference():
    result = paired_bootstrap([[1, 1, 1], [1, 1, 1], [1, 1, 1]], repetitions=200)
    assert result['difference'] == 1 and result['ci95'] == [1, 1]
    assert paired_bootstrap([[0, 0], [0, 0]], repetitions=200)['ci95'] == [0, 0]


def test_cohort_comparison_rejects_unpaired_or_repeated_maps():
    with pytest.raises(ValueError):
        validate_pairing([{'group': 'a'}], [{'group': 'b'}])
    with pytest.raises(ValueError):
        validate_pairing([{'group': 'a'}, {'group': 'a'}], [{'group': 'a'}, {'group': 'a'}])


def test_failure_diagnosis_does_not_call_infeasible_budget_a_policy_failure():
    result = failure_summary([{'success': False, 'shortest_path': 200, 'steps': 128,
                               'collisions': 0, 'trajectory': []}], 128)
    assert result['budget_infeasible'] == 1 and result['other_timeout'] == 0
