"""Plot seed-aware results and representative trajectories for the report."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ("sft", "ppo", "calibration", "risk", "full")
COLORS = ("#94a3b8", "#64748b", "#38bdf8", "#fb923c", "#22c55e")


def save(figure, root, name):
    figure.savefig(root / f"{name}.png", dpi=180)
    figure.savefig(root / f"{name}.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    root = Path(args.run_dir)
    analysis = json.loads((root / "analysis/summary.json").read_text())
    output = root / "analysis/figures"
    output.mkdir(parents=True, exist_ok=True)
    rows = analysis["rows"]
    seeds = analysis["config"]["experiment_seeds"]

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), constrained_layout=True)
    for row_index, split in enumerate(("test", "ood")):
        selected = {r["method"]: r for r in rows if r["split"] == split and r["size"] == "all"}
        for column, (metric, label) in enumerate((("success_rate", "Success rate"),
                                                  ("collision_rate", "Collision rate"),
                                                  ("noul_brier", "Noul Brier score"))):
            ax = axes[row_index, column]
            ax.bar(METHODS, [selected[m][metric + "_mean"] for m in METHODS],
                   yerr=[selected[m][metric + "_std"] for m in METHODS], color=COLORS, capsize=3)
            ax.set_title(f"{split.upper()}: {label}", fontsize=10)
            ax.tick_params(axis="x", labelrotation=25)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            ax.set_ylim(bottom=0)
    fig.suptitle("Three training seeds; bars show mean and sample standard deviation")
    save(fig, output, "main_results")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, split in zip(axes, ("test", "ood")):
        for method, color in zip(METHODS, COLORS):
            selected = sorted([r for r in rows if r["split"] == split and r["method"] == method
                               and r["size"] != "all"], key=lambda r: int(r["size"]))
            ax.errorbar([int(r["size"]) for r in selected], [r["success_rate_mean"] for r in selected],
                        yerr=[r["success_rate_std"] for r in selected], color=color, marker="o", label=method)
        ax.set(title=f"{split.upper()}: success by size", xlabel="Maze side length", ylabel="Success rate", ylim=(-.02, 1.02))
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    save(fig, output, "size_generalization")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, metric, title in zip(axes, ("success_rate", "critic_loss"),
                                 ("Completed training-episode success", "Critic regression loss")):
        for method, color in zip(METHODS[1:], COLORS[1:]):
            curves = []
            for seed in seeds:
                records = [json.loads(line) for line in (root / f"seed_{seed}" / method / "train.jsonl").read_text().splitlines()]
                curves.append([r[metric] if r[metric] is not None else np.nan for r in records])
            curves = np.array(curves)
            mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0, ddof=1)
            x = np.array([r["environment_steps"] for r in records])
            ax.plot(x, mean, color=color, label=method)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=.12)
        ax.set(title=title, xlabel="Environment transitions")
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    save(fig, output, "learning_curves")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, split in zip(axes, ("test", "ood")):
        for method, color in zip(METHODS, COLORS):
            records = []
            for seed in seeds:
                folder = f"eval_{method}" if split == "test" else f"ood_{method}"
                records.extend(json.loads((root / f"seed_{seed}" / folder / "episodes.json").read_text()))
            probabilities = np.array([r["initial_noul"] for r in records])
            outcomes = np.array([r["success"] for r in records])
            indices = np.minimum((probabilities * 10).astype(int), 9)
            x, y = [], []
            for b in range(10):
                mask = indices == b
                if mask.sum() >= 5:
                    x.append(probabilities[mask].mean())
                    y.append(outcomes[mask].mean())
            ax.plot(x, y, marker="o", color=color, label=method)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set(title=f"{split.upper()}: descriptive reliability", xlabel="Predicted success probability",
               ylabel="Observed success frequency", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    save(fig, output, "reliability")

    records = json.loads((root / f"seed_{seeds[0]}" / "eval_full/episodes.json").read_text())
    failures = sorted([r for r in records if not r["success"]], key=lambda r: r["group"])
    successes = sorted([r for r in records if r["success"]], key=lambda r: (-r["spec"]["size"], r["group"]))
    selected = (failures[:2] + successes[:1])[:3]
    if not selected:
        selected = records[:3]
    fig, axes = plt.subplots(1, len(selected), figsize=(4 * len(selected), 4), squeeze=False, constrained_layout=True)
    for ax, record in zip(axes[0], selected):
        spec = record["spec"]
        grid = np.zeros((spec["size"], spec["size"]))
        for r, c in spec["walls"]:
            grid[r, c] = 1
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        positions = np.array([p["position"] for p in record["trajectory"]])
        ax.plot(positions[:, 1], positions[:, 0], color="#2563eb", alpha=.65, linewidth=1.4)
        ax.scatter(spec["start"][1], spec["start"][0], c="#22c55e", marker="o", label="start")
        ax.scatter(spec["goal"][1], spec["goal"][0], c="#ef4444", marker="*", s=90, label="goal")
        ax.set_title(f"{'Success' if record['success'] else 'Timeout'}; {spec['size']}x{spec['size']}\n"
                     f"steps={record['steps']}, shortest={record['shortest_path']}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, -1].legend(fontsize=8, loc="lower right")
    save(fig, output, "trajectories")
    print(output)


if __name__ == "__main__":
    main()
