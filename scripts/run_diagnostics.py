"""Matched-checkpoint inference ablations and a single-seed initialization control."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from maze_rl.data import write_json
from maze_rl.evaluate import evaluate_checkpoint
from maze_rl.sft import train_sft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--data-dir", default="data/extended")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--initialization", action="store_true")
    args = parser.parse_args()
    root = Path(args.run_dir)
    base = json.loads((root / "config.json").read_text())
    for seed in map(int, args.seeds.split(",")):
        for mode in ("no_memory", "no_risk", "no_memory_no_risk"):
            config = deepcopy(base)
            config["seed"] = seed
            if "no_memory" in mode:
                config.update(memory_coef=0, use_memory_observations=False)
            if "no_risk" in mode:
                config["disable_risk"] = True
            destination = root / f"seed_{seed}" / "diagnostics" / mode
            if (destination / "metrics.json").exists():
                continue
            result = evaluate_checkpoint(root / f"seed_{seed}/full/last.pt", config, destination,
                                         args.data_dir, device=args.device)
            print(seed, mode, result["generated_episodes"], flush=True)
    if args.initialization:
        config = deepcopy(base)
        config.update(seed=17, backbone_weights=None)
        destination = root / "initialization_control"
        checkpoint = destination / "sft/best.pt"
        if not (destination / "sft/last.pt").exists():
            checkpoint = train_sft(config, destination / "sft", args.device, args.data_dir)
        for split in ("test", "ood"):
            folder = destination / split
            if not (folder / "metrics.json").exists():
                evaluate_checkpoint(checkpoint, config, folder, args.data_dir, split, args.device)
        write_json(destination / "interpretation.json", {
            "seed": 17, "scope": "single-seed SFT initialization diagnostic, not a three-seed PPO effect",
            "matching": "same architecture, task data, size sampler, SFT update budget and held-out cohorts",
            "difference": "random initialization instead of official pretrained transfer; newly initialized "
                          "structured embedding draws also differ between these initialization protocols"})


if __name__ == "__main__":
    main()
