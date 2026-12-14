import numpy as np
import torch

from maze_rl.env import MazeEnv, MazeSpec
from maze_rl.model import DecisionModel, GridTokenizer, memory_adjustment, policy_distribution
from maze_rl.ppo import compute_gae
from maze_rl.utils import load_checkpoint, save_checkpoint


def test_egocentric_geometry_and_relative_goal_are_size_invariant():
    tokenizer = GridTokenizer(16, "local")
    small = {"size": 8, "walls": [(3, 4)], "position": (3, 3), "goal": (5, 5),
             "remaining": 128, "max_steps": 128}
    large = {**small, "size": 16, "walls": [(7, 8)], "position": (7, 7), "goal": (9, 9)}
    a, b = tokenizer.encode(small), tokenizer.encode(large)
    assert len(a) == len(b) == tokenizer.max_length() == 38
    assert a[1:] == b[1:]  # only the explicit board-size token differs


def test_local_input_does_not_reveal_walls_outside_local_window():
    tokenizer = GridTokenizer(16, "local")
    obs = {"size": 16, "walls": [], "position": (7, 7), "goal": (12, 12)}
    assert tokenizer.encode(obs) == tokenizer.encode({**obs, "walls": [(0, 0), (15, 15)]})


def test_memory_counts_collisions_and_resets_between_episodes():
    env = MazeEnv()
    spec = MazeSpec(4, ((0, 1),), (0, 0), (3, 3))
    env.reset(spec)
    obs, *_ = env.step(1)
    assert obs["action_attempts"] == [0, 1, 0, 0]
    assert obs["neighbor_visits"] == [0, 0, 0, 0]
    env.step(2)
    obs, *_ = env.step(0)
    assert obs["neighbor_visits"][2] == 1
    assert env.reset(spec)["action_attempts"] == [0, 0, 0, 0]


def test_memory_adjustment_is_recorded_with_risk_support():
    obs = [{"neighbor_visits": [0, 3, 1, 0], "action_attempts": [0, 4, 0, 0]}]
    memory = memory_adjustment(obs, 1.5)
    assert memory[0, 1] < memory[0, 2] < memory[0, 0]
    heads = {"choice_logits": torch.zeros(1, 4), "risk_logits": torch.zeros(1, 4, 3)}
    before, adjustment = policy_distribution(heads, .5, exploration_adjustment=memory)
    after, _ = policy_distribution(heads, frozen_adjustment=adjustment)
    torch.testing.assert_close(before.probs, after.probs)


def test_task_deadline_does_not_bootstrap_unrealizable_future_return():
    rewards = torch.tensor([[1.], [100.]])
    terms = torch.tensor([[False], [True]])
    truncs = torch.tensor([[True], [False]])
    advantages, _ = compute_gae(rewards, torch.zeros_like(rewards), torch.full_like(rewards, 999),
                                 terms, truncs, bootstrap_truncated=False)
    torch.testing.assert_close(advantages, rewards)


def test_finite_horizon_potential_is_zero_at_timeout():
    spec = MazeSpec(4, (), (0, 0), (3, 3))
    env = MazeEnv(max_steps=1, shaping_coef=.2, finite_horizon=True)
    env.reset(spec)
    _, reward, term, trunc, _ = env.step(1)
    assert trunc and not term
    np.testing.assert_allclose(reward, -.02 + .2 * 6 / 4)


def test_local_minimind2_checkpoint_roundtrip_and_backward(tmp_path):
    torch.set_num_threads(2)
    model = DecisionModel("tiny", 16, "local", "minimind2")
    obs = MazeEnv().reset(MazeSpec(16, (), (7, 7), (9, 10)))
    ids, mask = model.tokenizer.batch([obs])
    output = model(ids, mask)
    output["choice_logits"].sum().backward()
    assert model.backbone.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    path = tmp_path / "local.pt"
    save_checkpoint(path, model)
    restored, _ = load_checkpoint(path)
    assert restored.encoding == "local" and restored.attention_style == "minimind2"
    assert restored.predict([obs]) == model.predict([obs])
