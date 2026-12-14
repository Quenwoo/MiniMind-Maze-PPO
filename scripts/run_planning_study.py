"""Memory-free planner study with matched new local-observation controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from maze_rl.cli import load_config
from maze_rl.data import frozen_cohorts, write_json
from maze_rl.evaluate import evaluate_checkpoint, evaluate_episodes
from maze_rl.ppo import train_ppo
from maze_rl.sft import train_sft
from maze_rl.utils import load_checkpoint, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/planning_26m.json")
    parser.add_argument("--data-dir", default="data/planning")
    parser.add_argument("--output", default="runs/planning_26m")
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-control", action="store_true")
    args = parser.parse_args()
    base = load_config(args.config)
    root = Path(args.output)
    registered = json.loads((root / "config.json").read_text())
    if registered != base:
        raise ValueError("Study does not match preregistered configuration")
    for seed in map(int, args.seeds.split(",")):
        if seed not in base["experiment_seeds"]:
            raise ValueError("Unregistered training seed")
        config = deepcopy(base)
        config["seed"] = seed
        if args.local_control:
            config["encoding"] = "local"
        run = root / ("local_controls" if args.local_control else "planner") / f"seed_{seed}"
        sft = run / "sft/best.pt"
        if not (run / "sft/last.pt").exists():
            sft = train_sft(config, run / "sft", args.device, args.data_dir)
        for variant in ("sft", "ppo", "calibration", "risk", "full"):
            # Local controls answer the combined-system comparison, rather
            # than repeating every risk factorial arm without global input.
            if args.local_control and variant not in ("sft", "ppo", "full"):
                continue
            checkpoint = sft if variant == "sft" else run / variant / "last.pt"
            if variant != "sft" and not checkpoint.exists():
                checkpoint = train_ppo(config, sft, run / variant, variant, args.device, args.data_dir)
            for split in ("test", "ood"):
                destination = run / f"{split}_{variant}"
                if not (destination / "metrics.json").exists():
                    result = evaluate_checkpoint(checkpoint, config, destination, args.data_dir,
                                                 split=split, device=args.device)
                    print("local" if args.local_control else "planner", seed, split, variant,
                          result["generated_episodes"], flush=True)
        if args.local_control:
            continue
        device = setup(seed, args.device)
        model, _ = load_checkpoint(run / "full/last.pt", device)
        cohorts = frozen_cohorts(base, args.data_dir)
        for mode, iterations in (("one_iteration", 1), ("eight_iterations", 8)):
            destination = run / "diagnostics" / mode
            if (destination / "metrics.json").exists():
                continue
            model.planner.iterations = iterations
            metrics, episodes = evaluate_episodes(model, cohorts["test"], config,
                                                  risk_coef=config["risk_coef"])
            write_json(destination / "metrics.json", {"mode": mode, "iterations": iterations,
                                                       "generated_episodes": metrics})
            write_json(destination / "episodes.json", episodes)
            print(seed, mode, metrics, flush=True)


if __name__ == "__main__":
    main()
