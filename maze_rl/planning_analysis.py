"""Separate memory-free architecture gains from within-architecture PPO effects."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .analysis import episode_value, paired_bootstrap, validate_pairing
from .data import write_json


def analyze(root):
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    seeds = config["experiment_seeds"]
    methods = [("planner", method) for method in ("sft", "ppo", "calibration", "risk", "full")]
    methods += [("local", method) for method in ("sft", "ppo", "full")]
    rows, cases, audits = [], {}, []
    for split in ("test", "ood"):
        cases[split] = {}
        for architecture, method in methods:
            key = architecture + "/" + method
            results, summaries = [], []
            for seed in seeds:
                folder = root / ("planner" if architecture == "planner" else "local_controls") / f"seed_{seed}"
                summary = json.loads((folder / f"{split}_{method}/metrics.json").read_text())
                records = json.loads((folder / f"{split}_{method}/episodes.json").read_text())
                validate_pairing(records, records)
                if results:
                    validate_pairing(results[0], records)
                results.append(records)
                summaries.append(summary)
                if split == "test" and method != "sft":
                    audit = json.loads((folder / method / "map_audit.json").read_text())
                    if audit["overlap"] or set(audit["training_groups"]) & set(audit["frozen_generated_holdouts"]):
                        raise ValueError("Training/test map leakage")
                    audits.append({"architecture": architecture, "method": method, "seed": seed,
                                   "training_maps": len(audit["training_groups"]), "overlap": 0})
            cases[split][key] = results
            for kind in ("all", "random", "corridor"):
                selected = [[r for r in records if kind == "all" or
                             (r["spec"].get("source") == "generated-corridor") == (kind == "corridor")]
                            for records in results]
                if not all(selected):
                    raise ValueError("Empty topology group")
                success = [np.mean([r["success"] for r in records]) for records in selected]
                collision = [sum(r["collisions"] for r in records) / sum(r["steps"] for r in records)
                             for records in selected]
                spl = [np.mean([r["spl"] for r in records]) for records in selected]
                brier = [np.mean([episode_value(r, "noul_brier") for r in records]) for records in selected]
                row = {"split": split, "architecture": architecture, "method": method, "topology": kind,
                       "seeds": len(seeds), "maps": len(selected[0])}
                for name, values in (("success_rate", success), ("collision_rate", collision),
                                      ("spl", spl), ("noul_brier", brier)):
                    row[name + "_mean"] = float(np.mean(values))
                    row[name + "_std"] = float(np.std(values, ddof=1))
                rows.append(row)
        reference = cases[split]["planner/full"][0]
        for key, records in cases[split].items():
            for seed_records in records:
                validate_pairing(reference, seed_records)

    effects = {}
    for split in ("test", "ood"):
        effects[split] = {}
        for left, right, label in (("planner/full", "local/ppo", "architecture_and_information"),
                                    ("planner/full", "local/full", "planning_vs_local_combined"),
                                    ("planner/full", "planner/ppo", "within_planner_combination"),
                                    ("planner/ppo", "planner/sft", "within_planner_ppo")):
            effects[split][label] = {}
            for metric in ("success_rate", "spl", "noul_brier"):
                delta = [[episode_value(a, metric) - episode_value(b, metric) for a, b in zip(
                    cases[split][left][i], cases[split][right][i])] for i in range(len(seeds))]
                effects[split][label][metric] = paired_bootstrap(delta)

    ablations = {}
    for mode in ("one_iteration", "eight_iterations"):
        metrics = []
        for seed in seeds:
            item = json.loads((root / f"planner/seed_{seed}/diagnostics/{mode}/metrics.json").read_text())
            metrics.append(item["generated_episodes"])
        ablations[mode] = {"success_rate_mean": float(np.mean([r["success_rate"] for r in metrics])),
                           "success_rate_std": float(np.std([r["success_rate"] for r in metrics], ddof=1)),
                           "collision_rate_mean": float(np.mean([r["collision_rate"] for r in metrics]))}
    topology = {}
    for split in ("test", "ood"):
        records = cases[split]["planner/full"][0]
        distance = [r["shortest_path"] for r in records]
        detours = [r["shortest_path"] / max(1, abs(r["spec"]["start"][0] - r["spec"]["goal"][0]) +
                                          abs(r["spec"]["start"][1] - r["spec"]["goal"][1])) for r in records]
        topology[split] = {"maps": len(records), "max_shortest_path": max(distance),
                           "max_detour_ratio": max(detours), "median_detour_ratio": float(np.median(detours)),
                           "infeasible_task_horizons": sum(d > config["max_steps"] for d in distance)}
    result = {"config": config, "rows": rows, "paired_effects": effects, "iteration_ablations": ablations,
              "topology": topology, "map_audits": audits,
              "interpretation": "Planner/local changes full-map access and architecture together; "
                                "within-planner contrast isolates calibration+risk. Both use zero external memory."}
    write_json(root / "analysis/summary.json", result)
    with (root / "analysis/comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    result = analyze(args.run_dir)
    print(json.dumps({"effects": result["paired_effects"], "ablations": result["iteration_ablations"]}, indent=2))


if __name__ == "__main__":
    main()
