import pytest
import torch

from maze_rl.ppo import (calibration_loss, completed_success_targets, compute_gae,
                         ppo_clip_loss)
from maze_rl.model import policy_distribution


def test_gae_matches_hand_calculated_terminal_return():
    r = torch.tensor([[1.], [2.]])
    v = torch.tensor([[.5], [.6]])
    nv = torch.tensor([[.6], [99.]])
    term = torch.tensor([[False], [True]])
    trunc = torch.zeros_like(term)
    advantages, returns = compute_gae(r, v, nv, term, trunc, gamma=1., lam=1.)
    torch.testing.assert_close(returns, torch.tensor([[3.], [2.]]))
    torch.testing.assert_close(advantages, torch.tensor([[2.5], [1.4]]))


def test_gae_truncation_bootstraps_final_state_without_reset_leak():
    r = torch.tensor([[1.], [100.]])
    v = torch.zeros_like(r)
    nv = torch.tensor([[2.], [999.]])
    term = torch.tensor([[False], [True]])
    trunc = torch.tensor([[True], [False]])
    advantages, _ = compute_gae(r, v, nv, term, trunc, gamma=.9, lam=1.)
    torch.testing.assert_close(advantages, torch.tensor([[2.8], [100.]]))


def test_clip_loss_handles_positive_and_negative_advantages():
    ratio = torch.tensor([1.5, .5])
    loss, kl, clipfrac = ppo_clip_loss(ratio.log(), torch.zeros(2), torch.tensor([1., -1.]), .2)
    assert loss.item() == pytest.approx(-.2)
    assert clipfrac == 1 and kl >= 0


def test_success_targets_do_not_call_unfinished_episodes_failures():
    term = torch.tensor([[False], [True], [False], [False], [False]])
    trunc = torch.tensor([[False], [False], [False], [True], [False]])
    labels, valid = completed_success_targets(term, trunc)
    assert labels[:, 0].tolist() == [1, 1, 0, 0, 0]
    assert valid[:, 0].tolist() == [True, True, True, True, False]


def test_risk_policy_falls_back_and_freezes_support_for_ppo():
    heads = {"choice_logits": torch.zeros(1, 4),
             "risk_logits": torch.tensor([[[0., 0., 5.], [0., 1., 4.],
                                            [0., 0., 8.], [0., 0., 6.]]])}
    old, frozen = policy_distribution(heads, risk_coef=.5)
    assert torch.isfinite(old.probs).all() and old.probs.argmax() == 1
    assert old.probs[0, 1] == 1
    # Even if risk predictions change entirely, a recorded rollout retains
    # identical old/new action support until the next data collection.
    heads["risk_logits"] = torch.randn(1, 4, 3)
    new, _ = policy_distribution(heads, frozen_adjustment=frozen)
    torch.testing.assert_close(old.probs, new.probs)


def test_calibration_ignores_censored_success_but_trains_risk():
    success_logit = torch.tensor([0.], requires_grad=True)
    risk_logit = torch.zeros(1, 4, 3, requires_grad=True)
    loss = calibration_loss({"noul_logits": success_logit, "risk_logits": risk_logit},
                            torch.zeros(1), torch.tensor([False]), torch.zeros(1, 4, dtype=torch.long))
    loss.backward()
    assert success_logit.grad.item() == 0
    assert risk_logit.grad.abs().sum() > 0
