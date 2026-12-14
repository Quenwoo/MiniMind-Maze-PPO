"""Freeze configuration, evaluation cohorts and source hashes before a new run."""
import argparse
import hashlib
from pathlib import Path

from maze_rl.cli import load_config
from maze_rl.data import frozen_cohorts, write_json
from maze_rl.utils import require_fresh_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/extended_26m.json")
    parser.add_argument("--data-dir", default="data/extended")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output)
    require_fresh_output(root)
    config = load_config(args.config)
    cohorts = frozen_cohorts(config, args.data_dir)
    write_json(root / "config.json", config)
    write_json(root / "cohorts.json", {split: [s.to_dict() for s in specs]
                                       for split, specs in cohorts.items()})
    write_json(root / "protocol.json", {
        "training_seeds": config["experiment_seeds"], "variants": ["sft", "ppo", "calibration", "risk", "full"],
        "primary_contrast": "full minus ppo", "primary_metric": "generated episode success rate",
        "selection": "SFT by public dev loss; PPO fixed final update; no test-based tuning",
        "budget_environment_steps_per_ppo_arm": config["num_envs"] * config["rollout_steps"] * config["ppo_updates"],
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path("maze_rl").glob("*.py"))}})
    print(root)


if __name__ == "__main__":
    main()
