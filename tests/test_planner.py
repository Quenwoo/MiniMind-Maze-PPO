import numpy as np
import pytest
import torch

from maze_rl.env import MazeEnv, MazeSpec, generate_maze
from maze_rl.model import DecisionModel, GridTokenizer
from maze_rl.planner import LearnedGridPlanner, neighbor_values
from maze_rl.utils import load_checkpoint, save_checkpoint


def test_planner_tokenizer_is_independent_of_all_visit_history():
    tokenizer = GridTokenizer(16, "planner")
    obs = MazeEnv().reset(MazeSpec(8, ((2, 3),), (3, 3), (6, 6)))
    changed = {**obs, "neighbor_visits": [17, 1, 0, 9], "action_attempts": [4, 7, 8, 2]}
    assert tokenizer.encode(obs) == tokenizer.encode(changed)
    assert len(tokenizer.encode(obs)) == 294
    assert tokenizer.encode(obs) != tokenizer.encode({**obs, "walls": [(2, 3), (7, 7)]})


def test_neighbors_do_not_wrap_between_rows_or_board_edges():
    grid = torch.tensor([[[1., 2.], [3., 4.]]])
    values = neighbor_values(grid, outside=-99)
    assert values[0, :, 0, 0].tolist() == [-99, 2, 3, -99]
    assert values[0, :, 1, 1].tolist() == [2, -99, -99, 3]


def test_cost_model_has_gradient_and_does_not_consume_oracle_labels():
    torch.manual_seed(9)
    planner = LearnedGridPlanner(8)
    board = torch.tensor([[[12, 11, 10], [11, 11, 11], [10, 11, 13]]])
    out = planner(board)
    loss = -out["q"][0, 1] + out["collision_logits"].square().mean()
    loss.backward()
    assert planner.collision_head[0].weight.grad.abs().sum() > 0
    assert out["costs"].min() >= .1


def test_corridor_generator_is_reproducible_connected_and_not_trivial():
    a = generate_maze(np.random.default_rng(7), 16, topology="corridor")
    b = generate_maze(np.random.default_rng(7), 16, topology="corridor")
    assert a == b and a.start in a.distances()
    assert a.distances()[a.start] >= 14 and len(a.walls) > 128
    excluded = generate_maze(np.random.default_rng(7), 16, topology="corridor",
                              excluded_groups={a.group_key()})
    assert excluded.group_key() != a.group_key()


def test_planner_checkpoint_candidates_and_memory_invariance(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(3)
    model = DecisionModel("tiny", 8, "planner", "minimind2", planner_iterations=8)
    obs = MazeEnv().reset(MazeSpec(8, ((1, 0),), (0, 0), (6, 6)))
    ids, mask = model.tokenizer.batch([obs])
    out = model(ids, mask)
    subset = model(ids, mask, torch.tensor([[3, 1]]))
    # Softmax renormalization is irrelevant: logits may shift by a constant
    # due to max-centering within a supplied candidate subset.
    torch.testing.assert_close(subset["choice_logits"].softmax(-1),
                               out["choice_logits"][:, [3, 1]].softmax(-1))
    torch.testing.assert_close(subset["risk_logits"], out["risk_logits"][:, [3, 1]])
    before = model.predict([obs])
    assert before == model.predict([{**obs, "neighbor_visits": [9] * 4, "action_attempts": [8] * 4}])
    path = tmp_path / "planner.pt"
    save_checkpoint(path, model)
    loaded, _ = load_checkpoint(path)
    assert loaded.planner_iterations == 8 and loaded.predict([obs]) == before


def test_distant_gap_changes_route_when_the_local_observation_is_identical():
    planner = LearnedGridPlanner(64)
    planner.collision_head = torch.nn.Linear(16, 1, bias=False)
    with torch.no_grad():
        planner.collision_head.weight.zero_()
        planner.collision_head.weight[0, 0] = 1
        planner.tile_embedding.weight.fill_(0)
        planner.tile_embedding.weight[:, 0] = -8
        planner.tile_embedding.weight[10, 0] = 8
    start, goal = (3, 2), (3, 5)
    lower = MazeSpec(8, tuple((r, 3) for r in range(7)), start, goal)
    upper = MazeSpec(8, tuple((r, 3) for r in range(1, 8)), start, goal)
    observations = [MazeEnv().reset(s) for s in (lower, upper)]
    local = GridTokenizer(8, "local")
    assert local.encode(observations[0]) == local.encode(observations[1])
    tokenizer = GridTokenizer(8, "planner")
    ids, _ = tokenizer.batch(observations)
    outputs = planner(ids[:, 38:].reshape(-1, 8, 8))
    assert outputs["q"].argmax(-1).tolist() == [2, 0]


def test_policy_forward_never_calls_environment_bfs(monkeypatch):
    torch.set_num_threads(2)
    model = DecisionModel("tiny", 8, "planner", "minimind2", planner_iterations=8)
    obs = {"size": 8, "walls": [(1, 0)], "position": (0, 0), "goal": (7, 7)}
    def forbidden(*args, **kwargs):
        raise AssertionError("Inference must not call BFS")
    monkeypatch.setattr(MazeSpec, "distances", forbidden)
    output = model.predict([obs])
    assert len(output) == 1 and set(output[0]["Choice"]) == {"north", "east", "south", "west"}


def test_memory_free_local_control_zeros_history_during_training_collection():
    from types import SimpleNamespace
    from maze_rl.ppo import RolloutCollector
    collector = object.__new__(RolloutCollector)
    collector.model = SimpleNamespace(tokenizer=GridTokenizer(8, "local"))
    collector.device = torch.device("cpu")
    collector.config = {"use_memory_observations": False, "training_sizes": [8]}
    obs = {"size": 8, "walls": [], "position": (2, 2), "goal": (7, 7),
           "neighbor_visits": [9] * 4, "action_attempts": [8] * 4}
    actual, _ = collector.encode([obs])
    expected, _ = collector.model.tokenizer.batch([
        {**obs, "neighbor_visits": [0] * 4, "action_attempts": [0] * 4}])
    torch.testing.assert_close(actual, expected)
