"""Measure forward-plus-distribution latency; exclude tokenization and environment work."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from maze_rl.data import write_json
from maze_rl.env import MazeEnv, MazeSpec
from maze_rl.model import memory_adjustment, policy_distribution
from maze_rl.utils import load_checkpoint, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=30)
    args = parser.parse_args()
    root = Path(args.run_dir)
    config = json.loads((root / "config.json").read_text())
    device = setup(17, args.device)
    model, _ = load_checkpoint(root / "seed_17/full/last.pt", device)
    model.eval()
    specs = json.loads((root / "cohorts.json").read_text())["test"][:args.batch_size]
    observations = [MazeEnv(config["max_steps"]).reset(MazeSpec.from_dict(s)) for s in specs]
    ids, mask = model.tokenizer.batch(observations, device)
    memory = memory_adjustment(observations, config["memory_coef"], device)
    times = []
    with torch.no_grad():
        for index in range(5 + args.repetitions):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            result, _ = policy_distribution(model(ids, mask), config["risk_coef"], config["risk_threshold"],
                                              exploration_adjustment=memory)
            result.probs.argmax(-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if index >= 5:
                times.append((time.perf_counter() - started) * 1000)
    output = {"device": str(device), "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
              "batch_size": len(observations), "tokens": ids.shape[1], "repetitions": len(times),
              "mean_batch_ms": float(np.mean(times)), "p50_batch_ms": float(np.median(times)),
              "p95_batch_ms": float(np.quantile(times, .95)),
              "amortized_ms_per_decision": float(np.mean(times) / len(observations)),
              "scope": "resident FP32 model forward and behavior distribution; excludes tokenization/environment"}
    write_json(root / "analysis" / f"latency_{device.type}.json", output)
    print(output)


if __name__ == "__main__":
    main()
