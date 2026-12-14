"""Generate a static comparison chart from observed experiment results."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit('Install plot dependencies with: pip install -e ".[plots]"') from e
    root = Path(args.run_dir)
    summary = json.loads((root / "comparison.json").read_text())
    names = list(summary)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    for ax, metric, title in zip(axes, ("success_rate", "collision_rate", "noul_brier"),
                                 ("Success rate (higher is better)", "Collision rate (lower is better)",
                                  "Noul Brier (lower is better)")):
        values = [summary[n][metric]["mean"] for n in names]
        std = [summary[n][metric]["std"] or 0 for n in names]
        has_std = all(summary[n][metric]["std"] is not None for n in names)
        ax.bar(names, values, yerr=std if has_std else None, capsize=3,
               color=["#94a3b8", "#64748b", "#38bdf8", "#fb923c", "#22c55e"][:len(names)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    figure.suptitle("MiniMind Maze: matched-budget calibration / risk ablation")
    figure.savefig(root / "comparison.png", dpi=180)
    plt.close(figure)
    print(root / "comparison.png")


if __name__ == "__main__":
    main()
