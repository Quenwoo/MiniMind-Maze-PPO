"""Refit Noul at episode start on complete rollouts from frozen greedy policies."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .analysis import paired_bootstrap, validate_pairing
from .data import SPLITS, read_jsonl, write_json
from .env import MazeEnv, MazeSpec, generate_maze
from .evaluate import evaluate_episodes
from .ppo import VARIANTS
from .utils import load_checkpoint, require_fresh_output, setup


SPLIT_SEEDS = {"calibration": 826043, "test": 926043}
PREDICTORS = ("original", "constant", "refit")


def sha256(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fresh_cohorts(sizes, per_size, excluded, wall_fraction, topology="random"):
    if per_size < 1:
        raise ValueError("Each split needs at least one map per size")
    used = set(excluded)
    cohorts = {}
    for split, seed in SPLIT_SEEDS.items():
        rng = np.random.default_rng(seed)
        maps = []
        for size in list(sizes) * per_size:
            spec = generate_maze(rng, size, wall_fraction, used, topology)
            maps.append(spec)
            used.add(spec.group_key())
        cohorts[split] = maps
    return cohorts


def failure_average_precision(success, p_success):
    """Stepwise PR-AUC with failure positive, evaluated at distinct score thresholds."""
    failure = 1 - np.asarray(success, dtype=int)
    scores = 1.0 - np.asarray(p_success, dtype=float)
    if failure.ndim != 1 or failure.shape != scores.shape:
        raise ValueError("Expected aligned one-dimensional targets and scores")
    if not failure.sum():
        return None
    order = np.argsort(-scores, kind="stable")
    score = scores[order]
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    true_positives = np.cumsum(failure[order])[ends]
    precision = true_positives / (ends + 1)
    recall_gains = np.diff(np.r_[0, true_positives]) / failure.sum()
    return float(recall_gains @ precision)


@torch.no_grad()
def start_features(model, specs, config):
    """Return the local backbone readout used directly by the original Noul head."""
    if model.encoding != "local":
        raise ValueError("This study uses the existing local-observation checkpoints")
    device = next(model.parameters()).device
    environment = MazeEnv(config["max_steps"])
    batch_size = config["eval_batch_size"]
    features = []
    for offset in range(0, len(specs), batch_size):
        observations = [environment.reset(spec) for spec in specs[offset:offset + batch_size]]
        if not config.get("use_memory_observations", True):
            for obs in observations:
                obs.update(neighbor_visits=[0] * 4, action_attempts=[0] * 4)
        ids, mask = model.tokenizer.batch(observations, device)
        hidden, _, _ = model.backbone(ids, attention_mask=mask)
        features.append(hidden[torch.arange(len(ids), device=device), mask.sum(-1) - 1].cpu())
    return torch.cat(features)


def fit_noul_head(features, success, l2):
    """Fit a separate linear Noul head on frozen features with the original Brier loss."""
    x = features.detach().to(dtype=torch.float64, device="cpu")
    y = torch.as_tensor(success, dtype=x.dtype)
    prevalence = y.mean()
    if not 0 < prevalence < 1:
        raise ValueError("Complete calibration episodes must include successes and failures")
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.01)
    x = (x - mean) / scale
    weight = torch.zeros(x.shape[1], dtype=x.dtype, requires_grad=True)
    bias = prevalence.logit().detach().requires_grad_(True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = ((x @ weight + bias).sigmoid() - y).square().mean() + l2 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        raw_weight = weight / scale
        return raw_weight, bias - mean @ raw_weight


def load_exclusions(run_dir, data_dir, seeds):
    public = {row["group"] for split in SPLITS for row in read_jsonl(data_dir / f"{split}.jsonl")}
    old_maps = json.loads((run_dir / "cohorts.json").read_text())
    original = {split: [MazeSpec.from_dict(row) for row in maps] for split, maps in old_maps.items()}
    old_groups = {spec.group_key() for maps in original.values() for spec in maps}
    training = set()
    for seed in seeds:
        for variant in VARIANTS:
            path = run_dir / f"seed_{seed}" / variant / "map_audit.json"
            audit = json.loads(path.read_text())
            if audit["overlap"] or set(audit["frozen_generated_holdouts"]) != old_groups:
                raise ValueError(f"Audit does not match the registered holdouts: {path}")
            training.update(audit["training_groups"])
    if training & old_groups:
        raise ValueError("Original training groups overlap the original holdouts")
    return {"public": public, "original_holdouts": old_groups, "ppo_training": training}, original["test"]


def outcomes(model, specs, config):
    _, episodes = evaluate_episodes(model, specs, config, config["risk_coef"])
    features = start_features(model, specs, config)
    with torch.no_grad():
        predictions = model.noul_head(features.to(next(model.parameters()).device)).sigmoid().flatten().cpu()
    if not np.allclose(predictions.numpy(), [r["initial_noul"] for r in episodes], atol=2e-6):
        raise ValueError("Extracted features do not reproduce the original start prediction")
    return features, episodes


def brief_episode(episode):
    return {"group": episode["group"], "size": episode["spec"]["size"], "success": episode["success"],
            "steps": episode["steps"], "collisions": episode["collisions"],
            "moves": "".join(step["action"][0].upper() for step in episode["trajectory"]),
            "original": episode["initial_noul"]}


def success_rate_by_size(calibration):
    outcomes = {}
    for row in calibration:
        outcomes.setdefault(row["size"], []).append(row["success"])
    return {size: float(np.mean(values)) for size, values in outcomes.items()}


def summarize(by_seed):
    tests = [records["test"] for records in by_seed.values()]
    for records in tests:
        validate_pairing(tests[0], records)
    labels = np.asarray([[r["success"] for r in records] for records in tests])
    rates = {seed: success_rate_by_size(records["calibration"]) for seed, records in by_seed.items()}
    scores = {name: [[r[name] for r in records] for records in tests] for name in PREDICTORS}
    scores["size_constant"] = [[rates[seed][r["size"]] for r in records["test"]]
                               for seed, records in by_seed.items()]
    losses, metrics = {}, {}
    for name, values in scores.items():
        predictions = np.asarray(values)
        losses[name] = (predictions - labels) ** 2
        aps = [failure_average_precision(y, p) for y, p in zip(labels, predictions)]
        metrics[name] = {"brier": float(losses[name].mean()),
                         "failure_pr_auc": float(np.mean(aps)) if None not in aps else None,
                         "brier_by_seed": losses[name].mean(1).tolist(), "failure_pr_auc_by_seed": aps}
    return {"failure_counts_by_seed": (~labels).sum(1).tolist(), "metrics": metrics,
            "calibration_success_rate_by_seed_and_size": rates,
            "paired_brier": {f"refit_minus_{name}": paired_bootstrap(losses["refit"] - losses[name])
                             for name in ("original", "constant", "size_constant")}}


def score_saved_episodes(output):
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text())
    by_seed = {seed: json.loads((output / f"seed_{seed}.json").read_text())
               for seed in protocol["training_seeds"]}
    summary = {"protocol": protocol, "scoring_sha256": sha256(__file__), **summarize(by_seed)}
    write_json(output / "summary.json", summary)
    return summary


def run_study(run_dir, data_dir, output, device, per_size=256, batch_size=192, l2=0.01):
    if batch_size < 1 or not np.isfinite(l2) or l2 <= 0:
        raise ValueError("Positive batch size and finite positive L2 penalty required")
    run_dir, data_dir, output = map(Path, (run_dir, data_dir, output))
    require_fresh_output(output)
    config = json.loads((run_dir / "config.json").read_text())
    seeds = config["experiment_seeds"]
    excluded, old_test = load_exclusions(run_dir, data_dir, seeds)
    cohorts = fresh_cohorts(config["training_sizes"], per_size, set.union(*excluded.values()),
                            config["wall_fraction"], config.get("maze_topology", "random"))
    groups = {split: {s.group_key() for s in specs} for split, specs in cohorts.items()}
    audit = {split: {name: len(current & previous) for name, previous in excluded.items()}
             for split, current in groups.items()}
    audit["calibration_test_overlap"] = len(groups["calibration"] & groups["test"])
    if any(overlap for split in groups for overlap in audit[split].values()) or audit["calibration_test_overlap"]:
        raise ValueError("New cohort overlaps a training or evaluation group")
    checkpoints = {seed: run_dir / f"seed_{seed}" / "full/last.pt" for seed in seeds}
    protocol = {"training_seeds": seeds, "split_seeds": SPLIT_SEEDS, "maps_per_size_per_split": per_size,
                "training_sizes": config["training_sizes"], "wall_fraction": config["wall_fraction"],
                "topology": config.get("maze_topology", "random"), "max_steps": config["max_steps"],
                "checkpoint_sha256": {seed: sha256(path) for seed, path in checkpoints.items()},
                "fit_objective": "start-state Brier loss plus L2 on standardized coefficients",
                "l2": l2, "eval_batch_size": batch_size, "policy": "frozen full, greedy", "audit": audit,
                "source_sha256": {f"maze_rl/{name}": sha256(Path(__file__).with_name(name))
                                  for name in ("noul_calibration.py", "evaluate.py", "model.py", "env.py", "ppo.py")}}
    write_json(output / "cohorts.json", {split: [s.to_dict() for s in specs] for split, specs in cohorts.items()})
    write_json(output / "protocol.json", protocol)
    device = setup(config["seed"], device, config.get("threads", 4))
    for seed, checkpoint in checkpoints.items():
        model, stored = load_checkpoint(checkpoint, device)
        if stored["variant"] != "full" or stored["update"] != config["ppo_updates"]:
            raise ValueError(f"Expected final full-policy checkpoint: {checkpoint}")
        deployed = {**stored["config"], "eval_batch_size": batch_size}
        model.eval().requires_grad_(False)
        print(f"Seed {seed}: verify frozen greedy policy against the original evaluation", flush=True)
        expected = json.loads((checkpoint.parent.parent / "eval_full/episodes.json").read_text())
        _, replay = evaluate_episodes(model, old_test, deployed, deployed["risk_coef"])
        validate_pairing(expected, replay)
        for old, new in zip(expected, replay):
            if brief_episode(old)["moves"] != brief_episode(new)["moves"] or old["success"] != new["success"]:
                raise ValueError(f"Seed {seed}: replay diverged on a registered test map")

        print(f"Seed {seed}: collect complete calibration episodes and fit Noul", flush=True)
        x, calibration = outcomes(model, cohorts["calibration"], deployed)
        labels = [r["success"] for r in calibration]
        constant = float(np.mean(labels))
        weight, bias = fit_noul_head(x, labels, l2)
        write_json(output / f"head_{seed}.json", {"weight": weight.tolist(), "bias": bias.item()})

        print(f"Seed {seed}: score the frozen test episodes with all three predictors", flush=True)
        x, test = outcomes(model, cohorts["test"], deployed)
        refit = (x.double() @ weight + bias).sigmoid().tolist()
        write_json(output / f"seed_{seed}.json", {
            "calibration": [brief_episode(r) for r in calibration],
            "test": [{**brief_episode(r), "constant": constant, "refit": p} for r, p in zip(test, refit)],
            "original_test_replay_matches": len(replay)})
    summary = score_saved_episodes(output)
    print(summary["metrics"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/extended_26m")
    parser.add_argument("--data-dir", default="data/extended")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", help="Save a fresh frozen-policy study in this directory")
    mode.add_argument("--score-existing", help="Recompute summary.json from saved calibration and test episodes")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--maps-per-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--l2", type=float, default=0.01)
    args = parser.parse_args()
    if args.score_existing:
        print(score_saved_episodes(args.score_existing)["metrics"])
    else:
        run_study(args.run_dir, args.data_dir, args.output, args.device,
                  args.maps_per_size, args.batch_size, args.l2)


if __name__ == "__main__":
    main()
