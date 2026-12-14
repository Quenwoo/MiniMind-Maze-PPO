"""On-policy PPO, GAE, calibrated success/risk heads and frozen risk constraints."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import frozen_cohorts, read_jsonl, write_json
from .env import MazeEnv, MazeSpec, generate_maze, teacher_labels
from .model import memory_adjustment, policy_distribution
from .utils import (append_log, load_checkpoint, metadata, require_fresh_output,
                    save_checkpoint, setup)

VARIANTS = {
    "ppo": dict(calibration=False, risk=False),
    "calibration": dict(calibration=True, risk=False),
    "risk": dict(calibration=False, risk=True),
    "full": dict(calibration=True, risk=True),
}


def compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.99, lam=0.95,
                bootstrap_truncated=True):
    """GAE on [time, env] tensors with explicit reset boundaries.

    delta_t = r_t + gamma * (1-terminated_t)*V(s_{t+1}) - V(s_t)
    A_t = delta_t + gamma*lambda*(1-terminated_t)*(1-truncated_t)*A_{t+1}

    A time-limit truncation bootstraps the final pre-reset state, while neither
    type of boundary propagates advantage from a different episode. A terminal
    goal never bootstraps. next_values must therefore precede automatic resets.
    """
    if not (rewards.shape == values.shape == next_values.shape == terminated.shape == truncated.shape):
        raise ValueError("GAE tensors must have identical [time, env] shapes")
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        boundary = terminated[t] | truncated[t]
        terminal = terminated[t] if bootstrap_truncated else boundary
        delta = rewards[t] + gamma * (~terminal).float() * next_values[t] - values[t]
        carry = delta + gamma * lam * (~boundary).float() * carry
        advantages[t] = carry
    return advantages, advantages + values


def ppo_clip_loss(new_logp, old_logp, advantages, clip_epsilon=0.2):
    # Actor loss: ratio compares exactly the behavior distribution used at
    # collection time, including its recorded risk adjustment. Detach old_logp.
    log_ratio = new_logp - old_logp.detach()
    ratio = log_ratio.exp()
    objective = torch.minimum(ratio * advantages,
                              ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages)
    approx_kl = ((ratio - 1) - log_ratio).mean()
    clip_fraction = ((ratio - 1).abs() > clip_epsilon).float().mean()
    return -objective.mean(), approx_kl, clip_fraction


def completed_success_targets(terminated, truncated):
    """Do not label right-censored partial episodes as failed episodes.

    For every completed episode segment in this rollout, each visited state's
    Noul target is its eventual success. Segments unfinished at the right edge
    have a false valid mask, including across the next environment reset.
    """
    labels = torch.zeros_like(terminated, dtype=torch.float32)
    valid = torch.zeros_like(terminated)
    outcome = torch.zeros(terminated.shape[1], device=terminated.device)
    known = torch.zeros(terminated.shape[1], dtype=torch.bool, device=terminated.device)
    for t in reversed(range(len(terminated))):
        boundary = terminated[t] | truncated[t]
        outcome = torch.where(boundary, terminated[t].float(), outcome)
        known = boundary | known
        labels[t], valid[t] = outcome, known
    return labels, valid


def calibration_loss(output, success, success_valid, risk_labels):
    # Brier is a proper scoring rule. Noul uses completed empirical outcomes;
    # Score uses independently computed counterfactual per-action risk labels.
    brier = (output["noul_logits"].sigmoid() - success).square()
    success_loss = (brier * success_valid.float()).sum() / success_valid.sum().clamp_min(1)
    risk_target = F.one_hot(risk_labels, 3).float()
    risk_loss = (output["risk_logits"].softmax(-1) - risk_target).square().sum(-1).mean()
    return success_loss + risk_loss


class RolloutCollector:
    def __init__(self, model, config, data_dir, rng, risk_coef):
        self.model, self.config, self.rng, self.risk_coef = model, config, rng, risk_coef
        self.device = next(model.parameters()).device
        self.environments = [MazeEnv(config["max_steps"], config["shaping_coef"], config["gamma"],
                                     finite_horizon=not config.get("bootstrap_time_limits", True))
                             for _ in range(config["num_envs"])]
        train_rows = read_jsonl(Path(data_dir) / "train.jsonl")
        self.pool = [MazeSpec.from_dict(r["spec"]) for r in train_rows
                     if r["spec"]["size"] in config["training_sizes"]
                     and r["noul"] and r["choice_valid"]]
        self.pool_by_size = {size: [spec for spec in self.pool if spec.size == size]
                             for size in config["training_sizes"]}
        self.excluded = {r["group"] for split in ("dev", "calibration", "test", "ood")
                         for r in read_jsonl(Path(data_dir) / f"{split}.jsonl")}
        self.generated_holdouts = {spec.group_key() for specs in frozen_cohorts(config, data_dir).values()
                                   for spec in specs}
        self.excluded.update(self.generated_holdouts)
        self.sampled_groups = set()
        self.observations = [env.reset(self.sample()) for env in self.environments]
        self.episode_returns = np.zeros(len(self.environments))
        self.episode_collisions = np.zeros(len(self.environments))

    def sample(self):
        if self.config.get("balance_training_sizes"):
            size = int(self.rng.choice(self.config["training_sizes"]))
            pool = self.pool_by_size[size]
            if pool and self.rng.random() < self.config["public_maze_fraction"]:
                spec = pool[int(self.rng.integers(len(pool)))]
            else:
                spec = generate_maze(self.rng, size, self.config["wall_fraction"], self.excluded,
                                     self.config.get("maze_topology", "random"))
        elif self.pool and self.rng.random() < self.config["public_maze_fraction"]:
            spec = self.pool[int(self.rng.integers(len(self.pool)))]
        else:
            size = int(self.rng.choice(self.config["training_sizes"]))
            spec = generate_maze(self.rng, size, self.config["wall_fraction"], self.excluded,
                                 self.config.get("maze_topology", "random"))
        group = spec.group_key()
        if group in self.excluded:
            raise AssertionError("Training map overlaps a frozen holdout")
        self.sampled_groups.add(group)
        return spec

    def encode(self, observations):
        if not self.config.get("use_memory_observations", True):
            observations = [{**obs, "neighbor_visits": [0] * 4, "action_attempts": [0] * 4}
                            for obs in observations]
        ids, mask = self.model.tokenizer.batch(observations, self.device)
        # A fixed rollout shape, even if a sampled vector contains smaller maps.
        length = self.model.tokenizer.max_length(self.config["training_sizes"])
        return F.pad(ids, (0, length - ids.shape[1])), F.pad(mask, (0, length - mask.shape[1]))

    @torch.no_grad()
    def collect(self):
        self.model.eval()
        records, episodes = [], []
        for _ in range(self.config["rollout_steps"]):
            ids, mask = self.encode(self.observations)
            heads = self.model(ids, mask)
            memory = memory_adjustment(self.observations, self.config.get("memory_coef", 0), self.device)
            dist, adjustment = policy_distribution(heads, self.risk_coef, self.config["risk_threshold"],
                                                   exploration_adjustment=memory)
            actions = dist.sample()
            rewards, terms, truncs, final_obs, risk_labels = [], [], [], [], []
            for i, (env, action) in enumerate(zip(self.environments, actions.cpu().tolist())):
                risk_labels.append(teacher_labels(env.spec, env.position)["risk"])
                obs, reward, term, trunc, info = env.step(action)
                final_obs.append(obs)
                rewards.append(reward)
                terms.append(term)
                truncs.append(trunc)
                self.episode_returns[i] += reward
                self.episode_collisions[i] += info["collision"]
                if term or trunc:
                    episodes.append({"success": float(term), "return": self.episode_returns[i],
                                     "steps": env.steps, "collisions": self.episode_collisions[i]})
                    self.episode_returns[i], self.episode_collisions[i] = 0, 0
            # Bootstrap final observations BEFORE resetting environments.
            next_ids, next_mask = self.encode(final_obs)
            next_values = self.model(next_ids, next_mask)["value"]
            records.append(dict(input_ids=ids, attention_mask=mask, actions=actions,
                                old_logp=dist.log_prob(actions), values=heads["value"],
                                adjustment=adjustment, next_values=next_values,
                                rewards=torch.tensor(rewards, device=self.device),
                                terminated=torch.tensor(terms, device=self.device),
                                truncated=torch.tensor(truncs, device=self.device),
                                risk_labels=torch.tensor(np.array(risk_labels), device=self.device)))
            self.observations = [env.reset(self.sample()) if term or trunc else obs
                                 for env, term, trunc, obs in zip(self.environments, terms, truncs, final_obs)]
        batch = {key: torch.stack([r[key] for r in records]) for key in records[0]}
        batch["advantages"], batch["returns"] = compute_gae(
            batch["rewards"], batch["values"], batch["next_values"], batch["terminated"],
            batch["truncated"], self.config["gamma"], self.config["gae_lambda"],
            self.config.get("bootstrap_time_limits", True))
        batch["success"], batch["success_valid"] = completed_success_targets(
            batch["terminated"], batch["truncated"])
        return {k: v.flatten(0, 1) for k, v in batch.items()}, episodes


def train_ppo(config, checkpoint, output_dir, variant="full", device="auto", data_dir="data/processed"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown PPO variant: {variant}")
    require_fresh_output(output_dir)
    device = setup(config["seed"], device, config.get("threads", 4))
    model, _ = load_checkpoint(checkpoint, device)
    if model.max_size < max(config["training_sizes"]):
        raise ValueError("PPO boards exceed checkpoint tokenizer capacity")
    # Loading a model consumes RNG; reset action sampling consistently per arm.
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    flags = VARIANTS[variant]
    risk_coef = config["risk_coef"] if flags["risk"] else 0.0
    collector = RolloutCollector(model, config, data_dir, rng, risk_coef)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["ppo_lr"], eps=1e-5)
    output = Path(output_dir)
    metadata(config, output, stage="ppo", variant=variant, initial_checkpoint=str(checkpoint),
             parameters=sum(p.numel() for p in model.parameters()))
    started, all_episodes = time.monotonic(), []
    for update in range(1, config["ppo_updates"] + 1):
        batch, episodes = collector.collect()
        all_episodes.extend(episodes)
        adv = batch["advantages"]
        batch["advantages"] = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        model.train()
        stats, stop = [], False
        for _ in range(config["ppo_epochs"]):
            indices = torch.randperm(len(adv), device=device)
            for start in range(0, len(indices), config["ppo_batch_size"]):
                ix = indices[start:start + config["ppo_batch_size"]]
                output_heads = model(batch["input_ids"][ix], batch["attention_mask"][ix])
                dist, _ = policy_distribution(output_heads, frozen_adjustment=batch["adjustment"][ix])
                actor, kl, clipfrac = ppo_clip_loss(dist.log_prob(batch["actions"][ix]),
                                                   batch["old_logp"][ix], batch["advantages"][ix],
                                                   config["clip_epsilon"])
                if kl.detach().item() > config["target_kl"]:
                    stop = True
                    break
                # Clipped Critic regression protects against a large value jump.
                old_values = batch["values"][ix]
                clipped_value = old_values + (output_heads["value"] - old_values).clamp(
                    -config["value_clip"], config["value_clip"])
                returns = batch["returns"][ix]
                critic = 0.5 * torch.maximum((output_heads["value"] - returns).square(),
                                             (clipped_value - returns).square()).mean()
                auxiliary = calibration_loss(output_heads, batch["success"][ix],
                                               batch["success_valid"][ix], batch["risk_labels"][ix])
                entropy = dist.entropy().mean()
                loss = actor + config["vf_coef"] * critic - config["entropy_coef"] * entropy
                if flags["calibration"]:
                    loss = loss + config["calibration_coef"] * auxiliary
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
                optimizer.step()
                stats.append([actor.item(), critic.item(), auxiliary.item(), entropy.item(),
                              kl.item(), clipfrac.item()])
            if stop:
                break
        means = np.mean(stats, axis=0).tolist() if stats else [0.0] * 6
        record = dict(zip(("actor_loss", "critic_loss", "calibration_loss", "entropy",
                           "approx_kl", "clip_fraction"), means))
        record.update(update=update, environment_steps=update * config["rollout_steps"] * config["num_envs"],
                      episodes=len(episodes), success_rate=float(np.mean([e["success"] for e in episodes]))
                      if episodes else None, early_stop=stop,
                      elapsed_seconds=time.monotonic() - started)
        append_log(output / "train.jsonl", record)
        if update % config["ppo_log_every"] == 0 or update == 1 or update == config["ppo_updates"]:
            print({"variant": variant, **record}, flush=True)
    save_checkpoint(output / "last.pt", model, optimizer, stage="ppo", variant=variant,
                    update=config["ppo_updates"], config=config, initial_checkpoint=str(checkpoint),
                    holdout_protocol="frozen-cohorts-v1")
    write_json(output / "map_audit.json", {"training_groups": sorted(collector.sampled_groups),
                                          "frozen_generated_holdouts": sorted(collector.generated_holdouts),
                                          "overlap": sorted(collector.sampled_groups & collector.excluded)})
    write_json(output / "summary.json", {"updates": config["ppo_updates"], "episodes": len(all_episodes),
                                        "training_success_rate": float(np.mean([e["success"] for e in all_episodes]))
                                        if all_episodes else None,
                                        "elapsed_seconds": time.monotonic() - started})
    return output / "last.pt"
