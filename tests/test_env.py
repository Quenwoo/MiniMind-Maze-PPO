import numpy as np
import pytest

from maze_rl.env import MazeEnv, MazeSpec, generate_maze, teacher_labels


def test_bfs_labels_and_collision_then_success():
    spec = MazeSpec(3, ((0, 0),), (1, 0), (1, 2))
    labels = teacher_labels(spec)
    np.testing.assert_array_equal(labels["choice"], [0, 1, 0, 0])
    assert labels["risk"].tolist() == [2, 0, 1, 2]
    env = MazeEnv(max_steps=4, shaping_coef=0)
    env.reset(spec)
    _, reward, term, trunc, info = env.step(0)
    assert reward == pytest.approx(-0.22)
    assert info["collision"] and not term and not trunc
    env.step(1)
    _, reward, term, trunc, _ = env.step(1)
    assert term and not trunc and reward == 1
    with pytest.raises(RuntimeError):
        env.step(1)


def test_time_limit_is_truncation_not_terminal():
    env = MazeEnv(max_steps=1)
    env.reset(MazeSpec(3, (), (0, 0), (2, 2)))
    obs, _, term, trunc, _ = env.step(1)
    assert trunc and not term and obs["remaining"] == 0


def test_success_on_last_step_takes_priority_over_truncation():
    env = MazeEnv(max_steps=1)
    env.reset(MazeSpec(2, (), (0, 0), (0, 1)))
    _, _, term, trunc, _ = env.step(1)
    assert term and not trunc


def test_unreachable_labels_and_all_optimal_ties():
    spec = MazeSpec(3, ((1, 2), (2, 1)), (0, 0), (2, 2))
    labels = teacher_labels(spec)
    assert labels["noul"] == 0
    np.testing.assert_array_equal(labels["choice"], [0, .5, .5, 0])
    assert labels["risk"].tolist() == [2, 1, 1, 2]


def test_map_groups_ignore_start_and_dihedral_transformations():
    spec = MazeSpec(4, ((0, 0), (0, 1)), (1, 1), (3, 2))
    other_start = MazeSpec(4, spec.walls, (2, 2), spec.goal)
    rotated = MazeSpec(4, ((0, 3), (1, 3)), (1, 2), (2, 0))
    assert spec.group_key() == other_start.group_key() == rotated.group_key()


def test_generator_is_reproducible_solvable_and_excludes_holdouts():
    a = generate_maze(np.random.default_rng(7))
    b = generate_maze(np.random.default_rng(7))
    assert a == b and a.start in a.distances()
    c = generate_maze(np.random.default_rng(7), excluded_groups={a.group_key()})
    assert c.group_key() != a.group_key()


@pytest.mark.parametrize("action", [-1, 4, 1.5, "east"])
def test_reject_invalid_actions(action):
    env = MazeEnv()
    env.reset(MazeSpec(2, (), (0, 0), (1, 1)))
    with pytest.raises(ValueError):
        env.step(action)
