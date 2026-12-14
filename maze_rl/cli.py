from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_config(path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/default.json").read_text())
    if path:
        config.update(json.loads(Path(path).read_text()))
    positive = ("max_steps", "sft_steps", "sft_batch_size", "sft_eval_every", "num_envs",
                "rollout_steps", "ppo_updates", "ppo_epochs", "ppo_batch_size", "ppo_log_every",
                "eval_episodes", "eval_batch_size", "threads")
    for name in positive:
        if not isinstance(config[name], int) or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not config["training_sizes"] or min(config["training_sizes"]) < 2:
        raise ValueError("training_sizes must be nonempty and >= 2")
    if max(config["training_sizes"]) > config["max_size"]:
        raise ValueError("training_sizes exceed max_size")
    for name in ("gamma", "gae_lambda", "public_maze_fraction", "wall_fraction"):
        if not 0 <= config[name] <= 1:
            raise ValueError(f"{name} must be within [0, 1]")
    return config


def main():
    parser = argparse.ArgumentParser(description="MiniMind Maze: expert SFT, PPO and calibrated risk-aware decisions")
    parser.add_argument("--config", help="JSON overrides on top of configs/default.json")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--data-dir", default="data/processed")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Download pinned NanoJev public expert records and audit splits")
    prepare.add_argument("--raw-dir", default="data/raw")
    sft = sub.add_parser("sft")
    sft.add_argument("--output", required=True)
    ppo = sub.add_parser("ppo")
    ppo.add_argument("--checkpoint", required=True)
    ppo.add_argument("--variant", choices=("ppo", "calibration", "risk", "full"), default="full")
    ppo.add_argument("--output", required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--baseline", choices=("random", "oracle"))
    evaluate.add_argument("--split", choices=("dev", "test", "ood"), default="test")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--no-memory", action="store_true", help="Ablate visit observations and visit penalty")
    evaluate.add_argument("--no-risk", action="store_true", help="Ablate predicted risk at inference")
    demo = sub.add_parser("demo")
    demo.add_argument("--checkpoint", required=True)
    demo.add_argument("--seed", type=int, default=47)
    demo.add_argument("--size", type=int, default=4)
    demo.add_argument("--output", help="Optional JSON replay output")
    experiments = sub.add_parser("experiments", help="SFT and four matched-budget PPO ablations")
    experiments.add_argument("--output", required=True)
    experiments.add_argument("--seeds", help="Comma-separated subset of configured seeds")
    experiments.add_argument("--resume", action="store_true", help="Skip completed stages with matching config")
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "prepare":
        from .data import augment_training_maps, prepare_data
        result = prepare_data(args.data_dir, config["max_size"], args.raw_dir)
        if config.get("augment_positions"):
            result["augmentation"] = augment_training_maps(args.data_dir, config.get("augment_positions", 64))
        if config.get("backbone_weights"):
            from .pretrained import download_backbone
            result["pretrained"] = download_backbone(config["backbone_weights"])
    elif args.command == "sft":
        from .sft import train_sft
        result = str(train_sft(config, args.output, args.device, args.data_dir))
    elif args.command == "ppo":
        from .ppo import train_ppo
        result = str(train_ppo(config, args.checkpoint, args.output, args.variant, args.device, args.data_dir))
    elif args.command == "evaluate":
        if not args.checkpoint and not args.baseline:
            parser.error("evaluate requires --checkpoint or --baseline")
        if args.checkpoint and args.baseline:
            parser.error("choose --checkpoint or --baseline")
        from .evaluate import evaluate_checkpoint
        if args.no_memory:
            config.update(memory_coef=0, use_memory_observations=False)
        if args.no_risk:
            config["disable_risk"] = True
        result = evaluate_checkpoint(args.checkpoint, config, args.output, args.data_dir,
                                     args.split, args.device, args.baseline)
    elif args.command == "experiments":
        from .experiments import run_experiments
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
        result = run_experiments(config, args.output, args.device, args.data_dir, seeds, args.resume)
    elif args.command == "summarize":
        from .experiments import summarize
        result = summarize(args.output)
    else:
        from .data import write_json
        from .env import ACTIONS, MazeEnv, generate_maze
        from .model import memory_adjustment, policy_distribution
        from .ppo import VARIANTS
        from .utils import load_checkpoint, setup
        device = setup(config["seed"], args.device, config["threads"])
        model, stored = load_checkpoint(args.checkpoint, device)
        model.eval()
        env = MazeEnv(config["max_steps"], config["shaping_coef"], config["gamma"],
                      finite_horizon=not config.get("bootstrap_time_limits", True))
        obs = env.reset(generate_maze(np.random.default_rng(args.seed), args.size))
        replay = {"spec": env.spec.to_dict(), "decisions": []}
        risk_coef = config["risk_coef"] if VARIANTS.get(stored.get("variant"), {}).get("risk") else 0.0
        print(env.render())
        while not env.done:
            decision = model.predict([obs])[0]
            with torch.no_grad():
                ids, mask = model.tokenizer.batch([obs], device)
                memory = memory_adjustment([obs], config.get("memory_coef", 0), device)
                dist, _ = policy_distribution(model(ids, mask), risk_coef, config["risk_threshold"],
                                               exploration_adjustment=memory)
                action = int(dist.probs.argmax(-1))
            decision["BehaviorChoice"] = dict(zip(ACTIONS, dist.probs[0].cpu().tolist()))
            decision["selected_action"] = ACTIONS[action]
            decision["position"] = obs["position"]
            replay["decisions"].append(decision)
            print(json.dumps(decision, ensure_ascii=False))
            obs, _, _, _, info = env.step(action)
            print(env.render())
        replay["result"] = info
        if args.output:
            write_json(args.output, replay)
        result = info
    print(json.dumps(result, ensure_ascii=False, indent=2))
