"""Frozen-cohort episode metrics and independent expert decision metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import ExpertDataset, frozen_cohorts, read_jsonl, write_json
from .env import ACTIONS, MazeEnv, MazeSpec, teacher_labels
from .model import memory_adjustment, policy_distribution
from .ppo import VARIANTS
from .utils import load_checkpoint, setup


def calibration_metrics(probabilities, labels, bins=10):
    p, y = np.asarray(probabilities, dtype=float), np.asarray(labels, dtype=float)
    if not len(p):
        return {"brier": None, "ece": None}
    if not (np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()):
        raise ValueError("Invalid probabilities")
    index = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(ece)}


def wilson_interval(successes, n):
    if not n:
        return [None, None]
    z, p = 1.96, successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, float(center - radius)), min(1.0, float(center + radius))]


def make_cohort(config, data_dir, split):
    """The same episode seeds/layouts are used for all arms and training seeds."""
    rows = read_jsonl(Path(data_dir) / f"{split}.jsonl")
    return frozen_cohorts(config, data_dir)[split], rows


@torch.no_grad()
def evaluate_episodes(model, specs, config, risk_coef=0.0, baseline=None):
    """Greedy learned policy or random/BFS control on exactly the same cohort."""
    if model is not None:
        model.eval()
        device = next(model.parameters()).device
    rng = np.random.default_rng(config["eval_seed"])
    results = []
    batch_size = config.get("eval_batch_size", 32)
    for offset in range(0, len(specs), batch_size):
        chunk = specs[offset:offset + batch_size]
        envs = [MazeEnv(config["max_steps"], config["shaping_coef"], config["gamma"],
                        finite_horizon=not config.get("bootstrap_time_limits", True)) for _ in chunk]
        observations = [env.reset(spec) for env, spec in zip(envs, chunk)]
        active = list(range(len(envs)))
        records = [{"spec": s.to_dict(), "group": s.group_key(), "success": False, "steps": 0,
                    "return": 0.0, "collisions": 0, "initial_noul": None, "trajectory": []} for s in chunk]
        while active:
            if model is not None:
                policy_obs = [observations[i] for i in active]
                if not config.get("use_memory_observations", True):
                    policy_obs = [{**obs, "neighbor_visits": [0] * 4, "action_attempts": [0] * 4}
                                  for obs in policy_obs]
                ids, mask = model.tokenizer.batch(policy_obs, device)
                heads = model(ids, mask)
                memory = memory_adjustment(policy_obs, config.get("memory_coef", 0), device)
                dist, _ = policy_distribution(heads, risk_coef, config["risk_threshold"],
                                               exploration_adjustment=memory)
                actions = dist.probs.argmax(-1).cpu().tolist()
                predictions = heads["noul_logits"].sigmoid().cpu().tolist()
            elif baseline == "oracle":
                actions = [int(teacher_labels(envs[i].spec, envs[i].position)["choice"].argmax())
                           for i in active]
                predictions = [1.0] * len(active)
            elif baseline == "random":
                actions, predictions = rng.integers(0, 4, len(active)).tolist(), [None] * len(active)
            else:
                raise ValueError("A model or a random/oracle baseline is required")
            next_active = []
            for i, action, prediction in zip(active, actions, predictions):
                record = records[i]
                if record["steps"] == 0:
                    record["initial_noul"] = prediction
                record["trajectory"].append({"position": envs[i].position, "action": ACTIONS[action]})
                obs, reward, term, trunc, info = envs[i].step(action)
                observations[i] = obs
                record["steps"] += 1
                record["return"] += reward
                record["collisions"] += int(info["collision"])
                record["success"] = bool(term)
                if not term and not trunc:
                    next_active.append(i)
            active = next_active
        for record, spec in zip(records, chunk):
            shortest = spec.distances().get(spec.start)
            record["shortest_path"] = shortest
            record["spl"] = float(record["success"] * shortest / max(shortest, record["steps"]))
        results.extend(records)
    return episode_metrics(results, include_noul=model is not None), results


def episode_metrics(results, include_noul=True):
    success = sum(r["success"] for r in results)
    metrics = {"episodes": len(results), "success_rate": success / len(results),
               "success_rate_wilson95": wilson_interval(success, len(results)),
               "mean_return": float(np.mean([r["return"] for r in results])),
               "mean_steps": float(np.mean([r["steps"] for r in results])),
               "collision_rate": sum(r["collisions"] for r in results) / sum(r["steps"] for r in results),
               "spl": float(np.mean([r["spl"] for r in results]))}
    if include_noul:
        metrics.update({f"noul_{k}": v for k, v in calibration_metrics(
            [r["initial_noul"] for r in results], [r["success"] for r in results]).items()})
    return metrics


@torch.no_grad()
def evaluate_experts(model, rows, config):
    from torch.utils.data import DataLoader
    model.eval()
    device = next(model.parameters()).device
    dataset = ExpertDataset(rows, model.tokenizer, config["max_steps"])
    loader = DataLoader(dataset, batch_size=config.get("eval_batch_size", 32), collate_fn=dataset.collate)
    correct, valid_count, risk_correct, risk_count = 0, 0, 0, 0
    probabilities, labels = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model(batch["input_ids"], batch["attention_mask"])
        chosen = output["choice_logits"].argmax(-1)
        # Any of the equally optimal public actions counts as correct.
        optimal = batch["choice"].gather(1, chosen[:, None]).squeeze(1) > 0
        correct += (optimal & batch["choice_valid"]).sum().item()
        valid_count += batch["choice_valid"].sum().item()
        risk_correct += (output["risk_logits"].argmax(-1) == batch["risk"]).sum().item()
        risk_count += batch["risk"].numel()
        probabilities.extend(output["noul_logits"].sigmoid().cpu().tolist())
        labels.extend(batch["noul"].cpu().tolist())
    return {"states": len(rows), "choice_accuracy": correct / max(valid_count, 1),
            "risk_accuracy": risk_correct / max(risk_count, 1),
            **{f"reachability_{k}": v for k, v in calibration_metrics(probabilities, labels).items()}}


def evaluate_checkpoint(checkpoint, config, output_dir, data_dir="data/processed", split="test",
                        device="auto", baseline=None):
    device = setup(config["seed"], device, config.get("threads", 4))
    if baseline:
        model, stored = None, {}
    else:
        model, stored = load_checkpoint(checkpoint, device)
    if stored.get("holdout_protocol") == "frozen-cohorts-v1":
        for key in ("eval_seed", "eval_episodes", "training_sizes", "wall_fraction", "balanced_cohorts", "maze_topology"):
            if config.get(key) != stored["config"].get(key):
                raise ValueError(f"{key} differs from the PPO checkpoint's frozen holdout protocol; "
                                 "evaluate with its training configuration")
    variant = stored.get("variant", "sft")
    risk_coef = config["risk_coef"] if VARIANTS.get(variant, {}).get("risk") else 0.0
    if config.get("disable_risk", False):
        risk_coef = 0.0
    cohort, rows = make_cohort(config, data_dir, split)
    metrics, episodes = evaluate_episodes(model, cohort, config, risk_coef, baseline)
    summary = {"checkpoint": str(checkpoint) if checkpoint else None, "variant": baseline or variant,
               "split": split, "eval_seed": config["eval_seed"], "config": config,
               "generated_episodes": metrics}
    summary["generated_episodes_by_size"] = {
        str(size): episode_metrics([r for r in episodes if r["spec"]["size"] == size], model is not None)
        for size in sorted({s.size for s in cohort})}
    if model is not None:
        summary["public_expert_states"] = evaluate_experts(model, rows, config)
        # Additional held-out public solvable starts; includes 8x8 mazes.
        public = [MazeSpec.from_dict(r["spec"]) for r in rows if r["noul"] and r["choice_valid"]]
        public_metrics, public_episodes = evaluate_episodes(model, public, config, risk_coef)
        summary["public_episodes"] = public_metrics
        summary["public_episodes_by_size"] = {
            str(size): episode_metrics([r for r in public_episodes if r["spec"]["size"] == size])
            for size in sorted({s.size for s in public})}
        write_json(Path(output_dir) / "public_episodes.json", public_episodes)
    write_json(Path(output_dir) / "metrics.json", summary)
    write_json(Path(output_dir) / "episodes.json", episodes)
    return summary
