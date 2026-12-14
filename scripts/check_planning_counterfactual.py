"""Test trained policies on identical local views with opposite distant openings."""
import argparse
import json
from pathlib import Path

import torch

from maze_rl.data import write_json
from maze_rl.env import MazeEnv, MazeSpec
from maze_rl.evaluate import evaluate_episodes
from maze_rl.model import GridTokenizer
from maze_rl.utils import load_checkpoint, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", default="runs/planning_26m", nargs="?")
    args = parser.parse_args()
    root = Path(args.run_dir)
    config = json.loads((root / "config.json").read_text())
    setup(17, "cpu", threads=4)
    specs = [MazeSpec(8, tuple((r, 3) for r in range(7)), (3, 2), (3, 5), "counterfactual-lower-gap"),
             MazeSpec(8, tuple((r, 3) for r in range(1, 8)), (3, 2), (3, 5), "counterfactual-upper-gap")]
    observations = [MazeEnv().reset(s) for s in specs]
    tokenizer = GridTokenizer(16, "local")
    assert tokenizer.encode(observations[0]) == tokenizer.encode(observations[1])
    result = {"local_observations_identical": True,
              "interpretation": "Separate diagnostic cases, not part of registered main test success. "
                                "Only distant gap geometry changes. No teacher output enters prediction."}
    for architecture, directory in (("planner", "planner"), ("local", "local_controls")):
        model, _ = load_checkpoint(root / directory / "seed_17/full/last.pt")
        prediction = model.predict(observations)
        changed = model.predict([{**o, "neighbor_visits": [4, 17, 9, 3], "action_attempts": [11] * 4}
                                 for o in observations]) if architecture == "planner" else None
        metrics, episodes = evaluate_episodes(model, specs, config, config["risk_coef"])
        result[architecture] = {"first_choice": [max(p["Choice"], key=p["Choice"].get) for p in prediction],
                                "predictions": prediction, "metrics": metrics, "episodes": episodes,
                                "exact_history_invariance": changed == prediction if changed is not None else None}
    assert result["planner"]["first_choice"] == ["south", "north"]
    assert result["planner"]["exact_history_invariance"]
    assert len(set(result["local"]["first_choice"])) == 1
    write_json(root / "analysis/counterfactual.json", result)
    print({key: value["first_choice"] for key, value in result.items() if isinstance(value, dict)})


if __name__ == "__main__":
    main()
