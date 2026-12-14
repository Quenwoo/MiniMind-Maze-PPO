from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch

from .data import write_json
from .model import DecisionModel


def setup(seed, device="auto", threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def save_checkpoint(path, model, optimizer=None, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"format_version": 1, "preset": model.preset, "max_size": model.max_size,
               "encoding": model.encoding,
               "attention_style": model.attention_style,
               "planner_iterations": model.planner_iterations,
               "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **metadata}
    if optimizer is not None:
        content["optimizer"] = optimizer.state_dict()
    temporary = path.with_suffix(".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    # Local project checkpoints contain only tensors and primitive metadata.
    content = torch.load(path, map_location="cpu", weights_only=True)
    if content.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    model = DecisionModel(content["preset"], content["max_size"], content.get("encoding", "grid"),
                          content.get("attention_style", "minimind3"), content.get("planner_iterations", 64))
    model.load_state_dict(content["model"], strict=True)
    return model.to(device), content


def metadata(config, output, **extra):
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                           text=True).strip()
    except subprocess.CalledProcessError:
        revision = None
    value = {"config": config, "python": sys.version, "torch": torch.__version__,
             "numpy": np.__version__, "cuda": torch.version.cuda,
             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
             "git_revision": revision, **extra}
    write_json(Path(output) / "metadata.json", value)


def append_log(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


def require_fresh_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is nonempty: {path}; choose a new run directory")
    path.mkdir(parents=True, exist_ok=True)
