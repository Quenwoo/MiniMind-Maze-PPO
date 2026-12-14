"""Exploratory same-checkpoint checks of learned costs and Actor residual."""
import argparse
import json
from pathlib import Path

import torch

from maze_rl.data import frozen_cohorts, write_json
from maze_rl.evaluate import evaluate_episodes
from maze_rl.utils import load_checkpoint, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", default="runs/planning_26m", nargs="?")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(args.run_dir)
    config = json.loads((root / "config.json").read_text())
    device = setup(17, args.device)
    cohort = frozen_cohorts(config, "data/planning")["test"]
    for mode in ("random_cost", "no_actor_residual"):
        model, _ = load_checkpoint(root / "planner/seed_17/full/last.pt", device)
        if mode == "random_cost":
            torch.manual_seed(99107)
            model.planner.apply(model._initialize)
        else:
            with torch.no_grad():
                model.choice_query.weight.zero_()
                model.geometry_choice.weight.zero_()
        metrics, episodes = evaluate_episodes(model, cohort, config, config["risk_coef"])
        destination = root / "component_diagnostics" / mode
        write_json(destination / "metrics.json", {"seed": 17, "mode": mode,
                                                  "scope": "exploratory inference-only diagnostic, not retraining",
                                                  "generated_episodes": metrics})
        write_json(destination / "episodes.json", episodes)
        print(mode, metrics, flush=True)


if __name__ == "__main__":
    main()
