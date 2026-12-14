"""Matched SFT initialization and PPO budget for a 2x2 calibration/risk ablation."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np

from .data import write_json
from .evaluate import evaluate_checkpoint
from .ppo import VARIANTS, train_ppo
from .sft import train_sft
from .utils import require_fresh_output


def summarize(output):
    output = Path(output)
    records = []
    for path in sorted(output.glob("seed_*/eval_*/metrics.json")):
        metrics = json.loads(path.read_text())
        if metrics.get("split") != "test" or metrics.get("variant") not in ("sft", *VARIANTS):
            continue
        records.append({"seed": int(path.parent.parent.name.split("_")[-1]),
                        "variant": metrics["variant"],
                        **{k: metrics["generated_episodes"][k] for k in
                           ("success_rate", "mean_return", "collision_rate", "spl", "noul_brier", "noul_ece")}})
    if not records:
        raise ValueError("No experiment metrics found")
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    aggregate = {}
    for variant in ("sft", *VARIANTS):
        selected = [r for r in records if r["variant"] == variant]
        if selected:
            aggregate[variant] = {"seeds": len(selected), **{key: {
                "mean": float(np.mean([r[key] for r in selected])),
                "std": float(np.std([r[key] for r in selected], ddof=1)) if len(selected) > 1 else None}
                for key in records[0] if key not in ("seed", "variant")}}
    write_json(output / "comparison.json", aggregate)
    return aggregate


def run_experiments(config, output_dir, device="auto", data_dir="data/processed", seeds=None, resume=False):
    if not resume:
        require_fresh_output(output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    config_path = Path(output_dir) / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration mismatch; use a new output directory")
    if not config_path.exists():
        write_json(config_path, config)
    selected_seeds = config["experiment_seeds"] if seeds is None else seeds
    if not set(selected_seeds).issubset(config["experiment_seeds"]):
        raise ValueError("Requested seed is absent from the registered experiment config")
    for seed in selected_seeds:
        run_config = deepcopy(config)
        run_config["seed"] = seed
        root = Path(output_dir) / f"seed_{seed}"
        sft = root / "sft" / "best.pt"
        if not (resume and (root / "sft" / "last.pt").exists()):
            sft = train_sft(run_config, root / "sft", device, data_dir)
        for split in config.get("eval_splits", ["test"]):
            destination = root / ("eval_sft" if split == "test" else f"{split}_sft")
            if not (resume and (destination / "metrics.json").exists()):
                evaluate_checkpoint(sft, run_config, destination, data_dir, split=split, device=device)
        for variant in VARIANTS:
            checkpoint = root / variant / "last.pt"
            if not (resume and checkpoint.exists()):
                checkpoint = train_ppo(run_config, sft, root / variant, variant, device, data_dir)
            for split in config.get("eval_splits", ["test"]):
                destination = root / (f"eval_{variant}" if split == "test" else f"{split}_{variant}")
                if not (resume and (destination / "metrics.json").exists()):
                    evaluate_checkpoint(checkpoint, run_config, destination, data_dir, split=split, device=device)
    return summarize(output_dir)
