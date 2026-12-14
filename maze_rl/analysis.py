"""Paired, seed-aware analysis of registered experiments and failure trajectories."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import write_json

METHODS = ("sft", "ppo", "calibration", "risk", "full")
METRICS = ("success_rate", "collision_rate", "spl", "noul_brier", "noul_ece", "mean_steps")


def paired_bootstrap(differences, repetitions=10000, seed=67091):
    """Resample training seeds AND the same maze indices for each paired arm.

    All methods and training seeds share a frozen maze cohort. Resampling the
    same maze indices across selected training seeds preserves that pairing.
    With only three training seeds these intervals remain exploratory.
    """
    delta = np.asarray(differences, dtype=float)
    if delta.ndim != 2 or not delta.size or not np.isfinite(delta).all():
        raise ValueError("Expected finite [training seed, maze] paired differences")
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, repetitions, 200):
        n = min(200, repetitions - start)
        seeds = rng.integers(delta.shape[0], size=(n, delta.shape[0]))
        cases = rng.integers(delta.shape[1], size=(n, delta.shape[1]))
        draws = delta[seeds[:, :, None], cases[:, None, :]]
        estimates.extend(draws.mean(axis=(1, 2)).tolist())
    interval = np.quantile(estimates, [.025, .975]).tolist()
    return {"difference": float(delta.mean()), "ci95": interval,
            "training_seeds": delta.shape[0], "maze_cases": delta.shape[1],
            "bootstrap_repetitions": repetitions, "bootstrap_seed": seed}


def validate_pairing(left, right):
    keys = lambda records: [r["group"] for r in records]
    if keys(left) != keys(right):
        raise ValueError("Experiments do not share the same ordered frozen maze cohort")
    if len(set(keys(left))) != len(left):
        raise ValueError("Generated cohort contains repeated map groups")


def episode_value(record, metric):
    if metric == "success_rate":
        return float(record["success"])
    if metric == "spl":
        return record["spl"]
    if metric == "noul_brier":
        return (record["initial_noul"] - float(record["success"])) ** 2
    raise ValueError(metric)


def failure_summary(records, budget):
    counts = {"success": 0, "budget_infeasible": 0, "collision_dominated": 0,
              "oscillation": 0, "other_timeout": 0}
    for record in records:
        if record["success"]:
            reason = "success"
        elif record["shortest_path"] > budget:
            reason = "budget_infeasible"
        elif record["collisions"] / record["steps"] >= .3:
            reason = "collision_dominated"
        elif len({tuple(s["position"]) for s in record["trajectory"][-16:]}) <= 4:
            reason = "oscillation"
        else:
            reason = "other_timeout"
        counts[reason] += 1
    return counts


def analyze_run(run_dir):
    root = Path(run_dir)
    config = json.loads((root / "config.json").read_text())
    seeds = config["experiment_seeds"]
    collected, episode_sets, rows = {}, {}, []
    for split in ("test", "ood"):
        collected[split], episode_sets[split] = {}, {}
        for method in METHODS:
            summaries, episodes = [], []
            for seed in seeds:
                folder = root / f"seed_{seed}" / (f"eval_{method}" if split == "test" else f"ood_{method}")
                summary = json.loads((folder / "metrics.json").read_text())
                if summary["variant"] != method or summary["split"] != split:
                    raise ValueError("Wrong method/split metadata")
                records = json.loads((folder / "episodes.json").read_text())
                validate_pairing(records, records)
                if episodes:
                    validate_pairing(episodes[0], records)
                summaries.append(summary)
                episodes.append(records)
            collected[split][method] = summaries
            episode_sets[split][method] = episodes
            for size in ("all", *map(str, config["training_sizes"])):
                values = []
                for summary in summaries:
                    values.append(summary["generated_episodes"] if size == "all" else
                                  summary["generated_episodes_by_size"][size])
                row = {"split": split, "method": method, "size": size, "seeds": len(seeds)}
                for metric in METRICS:
                    samples = [v[metric] for v in values]
                    row[metric + "_mean"] = float(np.mean(samples))
                    row[metric + "_std"] = float(np.std(samples, ddof=1)) if len(seeds) > 1 else None
                rows.append(row)
        for method in METHODS:
            for seed_index in range(len(seeds)):
                validate_pairing(episode_sets[split]["ppo"][seed_index],
                                 episode_sets[split][method][seed_index])

    effects = {}
    for split in ("test", "ood"):
        effects[split] = {}
        for method, reference in (("ppo", "sft"), ("calibration", "ppo"),
                                   ("risk", "ppo"), ("full", "ppo")):
            key = f"{method}_minus_{reference}"
            effects[split][key] = {}
            for metric in ("success_rate", "spl", "noul_brier"):
                difference = [[episode_value(a, metric) - episode_value(b, metric)
                               for a, b in zip(episode_sets[split][method][i],
                                               episode_sets[split][reference][i])]
                              for i in range(len(seeds))]
                effects[split][key][metric] = paired_bootstrap(difference)
        interaction = [[float(f["success"]) - float(c["success"]) - float(r["success"]) + float(p["success"])
                        for f, c, r, p in zip(episode_sets[split]["full"][i],
                                             episode_sets[split]["calibration"][i],
                                             episode_sets[split]["risk"][i],
                                             episode_sets[split]["ppo"][i])]
                       for i in range(len(seeds))]
        effects[split]["factorial_interaction"] = paired_bootstrap(interaction)

    audits = []
    for seed in seeds:
        for method in METHODS[1:]:
            audit = json.loads((root / f"seed_{seed}" / method / "map_audit.json").read_text())
            overlap = set(audit["training_groups"]) & set(audit["frozen_generated_holdouts"])
            if audit["overlap"] or overlap:
                raise ValueError("Training/evaluation leakage detected")
            audits.append({"seed": seed, "method": method,
                           "training_maps": len(audit["training_groups"]), "overlap": 0})
    failures = {split: {method: failure_summary([r for seed in episode_sets[split][method] for r in seed],
                                               config["max_steps"]) for method in METHODS}
                for split in ("test", "ood")}
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    with (output / "metrics_by_size.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"config": config, "seed_count": len(seeds), "rows": rows,
               "paired_effects": effects, "failure_categories": failures, "map_audits": audits,
               "interpretation": "Differences are method minus reference. Positive success/SPL and "
                                 "negative Brier are favorable. Three training seeds give limited precision."}
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    result = analyze_run(args.run_dir)
    print(json.dumps({"seeds": result["seed_count"], "rows": len(result["rows"]),
                      "primary_effect": result["paired_effects"]["test"]["full_minus_ppo"]}, indent=2))


if __name__ == "__main__":
    main()
