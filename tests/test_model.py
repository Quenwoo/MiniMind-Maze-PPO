import pytest
import torch

from maze_rl.env import MazeEnv, MazeSpec
from maze_rl.model import DecisionModel, GridTokenizer
from maze_rl.utils import load_checkpoint, save_checkpoint


@pytest.fixture
def model_and_obs():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = DecisionModel("tiny")
    env = MazeEnv()
    obs = env.reset(MazeSpec(4, ((1, 0),), (0, 0), (3, 3)))
    return model, obs


def test_candidate_reordering_and_subsets_preserve_shared_scores(model_and_obs):
    model, obs = model_and_obs
    ids, mask = model.tokenizer.batch([obs])
    full = model(ids, mask)
    subset = model(ids, mask, torch.tensor([[3, 1]]))
    torch.testing.assert_close(subset["choice_logits"], full["choice_logits"][:, [3, 1]])
    torch.testing.assert_close(subset["risk_logits"], full["risk_logits"][:, [3, 1]])
    probs = subset["choice_logits"].softmax(-1)
    assert probs.sum().item() == pytest.approx(1)
    with pytest.raises(ValueError):
        model(ids, mask, torch.tensor([[1, 1]]))


def test_padding_does_not_change_predictions(model_and_obs):
    model, obs = model_and_obs
    large = MazeEnv().reset(MazeSpec(8, (), (0, 0), (7, 7)))
    ids, mask = model.tokenizer.batch([obs])
    solo = model(ids, mask)
    ids, mask = model.tokenizer.batch([obs, large])
    together = model(ids, mask)
    for key in solo:
        torch.testing.assert_close(solo[key], together[key][:1], atol=2e-6, rtol=1e-5)


def test_backward_reaches_actor_critic_and_backbone(model_and_obs):
    model, obs = model_and_obs
    ids, mask = model.tokenizer.batch([obs])
    out = model(ids, mask)
    loss = -out["choice_logits"].log_softmax(-1)[0, 1] + out["value"].square().mean()
    loss = loss + out["risk_logits"].square().mean() + out["noul_logits"].square().mean()
    loss.backward()
    assert model.backbone.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    assert model.choice_query.weight.grad.abs().sum() > 0
    assert model.value_head.weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip(model_and_obs, tmp_path):
    model, obs = model_and_obs
    original = model.predict([obs])
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, stage="test")
    loaded, metadata = load_checkpoint(path)
    assert metadata["stage"] == "test"
    assert loaded.predict([obs]) == original


def test_tokenizer_never_truncates_oversized_map():
    tokenizer = GridTokenizer(max_size=4)
    obs = MazeEnv().reset(MazeSpec(8, (), (0, 0), (7, 7)))
    with pytest.raises(ValueError):
        tokenizer.encode(obs)
