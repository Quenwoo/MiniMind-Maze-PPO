"""Pinned public expert data, leakage audit, and typed-head supervision."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

import numpy as np
import torch
from torch.utils.data import Dataset

from .env import ACTIONS, MazeSpec, generate_maze, teacher_labels

DATASET_ID = "C-Tianyu/NanoJev-Data"
REVISION = "7afc5257c0f3ff0ba08512729888a51d94b40e7e"
SPLITS = ("train", "dev", "calibration", "test", "ood")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def frozen_cohorts(config, data_dir):
    """Pre-freeze generated held-out maps before PPO samples training maps.

    Different seeds alone do not ensure layout independence on a tiny grid.
    Also exclude each generated split from subsequent generated splits.
    """
    excluded = {r["group"] for s in SPLITS
                for r in read_jsonl(Path(data_dir) / f"{s}.jsonl")}
    cohorts = {}
    for split, offset in (("dev", 0), ("test", 100000), ("ood", 200000)):
        rng = np.random.default_rng(config["eval_seed"] + offset)
        fraction = 0.40 if split == "ood" else config["wall_fraction"]
        specs = []
        for index in range(config["eval_episodes"]):
            size = (config["training_sizes"][index % len(config["training_sizes"])]
                    if config.get("balanced_cohorts", False) else int(rng.choice(config["training_sizes"])))
            spec = generate_maze(rng, int(size), fraction, excluded, config.get("maze_topology", "random"))
            specs.append(spec)
            excluded.add(spec.group_key())
        cohorts[split] = specs
    return cohorts


def download_file(relative, raw_dir, expected_sha):
    dest = Path(raw_dir) / relative
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected_sha:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{relative}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected_sha:
                raise ValueError(f"SHA256 mismatch: {relative}")
            temporary = dest.with_suffix(dest.suffix + ".part")
            temporary.write_bytes(content)
            temporary.replace(dest)
            return dest
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def prepare_data(output_dir="data/processed", max_size=8, raw_dir="data/raw"):
    """Use public gold_probs.action/optimal_actions, not synthetic expert substitutes.

    Original splits are respected. Cross-split D4-equivalent map/goal groups are
    removed from lower-priority splits (train last); duplicate physical states
    within a split are collapsed. Audit counts and source hashes are persisted.
    """
    manifest_path = Path(__file__).resolve().parents[1] / "third_party/nanojev/DATA_FILES.json"
    checksums = {p: r["sha256"] for p, r in json.loads(manifest_path.read_text())["files"].items()}
    records, files = {}, {}
    for split in SPLITS:
        rows = []
        for prefix in ("stage2", "games_v4/data/scaled_games_v4b/policy"):
            relative = f"{prefix}/{split}.jsonl"
            path = download_file(relative, raw_dir, checksums[relative])
            files[relative] = checksums[relative]
            rows.extend(read_jsonl(path))
        records[split] = rows

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    assigned, stats = {}, {}
    for split in ("test", "ood", "calibration", "dev", "train"):
        converted, seen = [], set()
        stats[split] = {"input_rows": len(records[split]), "non_maze_or_oversize": 0,
                        "cross_split_map_removed": 0, "duplicate_state_removed": 0}
        for row in records[split]:
            state = row.get("metadata", {}).get("environment_state", {})
            if state.get("game") not in ("grid_navigation", "scaled_maze") or state["size"] > max_size:
                stats[split]["non_maze_or_oversize"] += 1
                continue
            spec = MazeSpec.from_dict(state)
            group = spec.group_key()
            if group in assigned and assigned[group] != split:
                stats[split]["cross_split_map_removed"] += 1
                continue
            key = json.dumps([spec.size, spec.walls, spec.start, spec.goal])
            if key in seen:
                stats[split]["duplicate_state_removed"] += 1
                continue
            seen.add(key)
            assigned[group] = split
            labels = teacher_labels(spec)
            # Choice targets are the actual public expert distribution. Only
            # the custom per-action risk taxonomy is derived independently.
            public_probs = row.get("gold_probs", {}).get("action")
            public_optimal = row.get("optimal_actions", {}).get("action", [])
            if public_probs:
                target = np.array([public_probs.get(a, 0.0) for a in ACTIONS], dtype=np.float32)
            elif public_optimal:
                target = np.array([float(a in public_optimal) for a in ACTIONS], dtype=np.float32)
            else:
                raise ValueError(f"Missing public expert action target: {row['id']}")
            if target.sum() <= 0:
                raise ValueError(f"Empty expert distribution: {row['id']}")
            target /= target.sum()
            # Reject orientation/schema mistakes instead of silently replacing
            # source annotations with an internally generated optimal policy.
            if labels["choice_valid"] and not np.allclose(target, labels["choice"], atol=1e-5):
                raise ValueError(f"Public expert/BFS disagreement: {row['id']}")
            solvable = float(row["gold"]["solvable"])
            if solvable != labels["noul"]:
                raise ValueError(f"Solvability mismatch: {row['id']}")
            converted.append({"id": row["id"], "source_group": row["metadata"].get("source_group_id"),
                              "group": group, "spec": spec.to_dict(), "choice": target.tolist(),
                              "choice_valid": labels["choice_valid"], "noul": solvable,
                              "risk": labels["risk"].tolist()})
        (output / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in converted))
        stats[split].update(rows=len(converted), maps=len({r["group"] for r in converted}),
                            solvable=sum(r["noul"] for r in converted))
        if not converted:
            raise ValueError(f"No usable rows for {split}; increase max_size")
    provenance = {"dataset": DATASET_ID, "revision": REVISION, "max_size": max_size,
                  "files_sha256": files, "statistics": stats,
                  "choice_source": "public gold_probs.action / optimal_actions.action",
                  "noul_sft_target": "public gold.solvable (reachability, not empirical policy success)",
                  "risk_target": "independently computed: 0 progress, 1 legal nonprogress, 2 collision",
                  "split_protocol": "official splits; D4 map+goal disjoint, holdout priority"}
    write_json(output / "provenance.json", provenance)
    return provenance


def augment_training_maps(data_dir, max_positions_per_map=64):
    """Derive extra expert positions on public TRAIN maps only; keep provenance.

    Original expert labels remain byte-for-byte in the processed original rows.
    Additional BFS labels are explicitly identified as derived supervision.
    """
    root = Path(data_dir)
    original = read_jsonl(root / "train.jsonl")
    heldout = {r["group"] for split in SPLITS if split != "train"
               for r in read_jsonl(root / f"{split}.jsonl")}
    seen_groups, extra = set(), []
    for row in original:
        if row["group"] in seen_groups:
            continue
        seen_groups.add(row["group"])
        if row["group"] in heldout:
            raise AssertionError("Derived expert map overlaps holdout")
        base = MazeSpec.from_dict(row["spec"])
        positions = sorted(p for p in base.distances() if p != base.goal)
        rng = np.random.default_rng(int(row["group"][:8], 16))
        if len(positions) > max_positions_per_map:
            positions = [positions[i] for i in rng.choice(len(positions), max_positions_per_map, replace=False)]
        for position in positions:
            spec = MazeSpec(base.size, base.walls, position, base.goal, "derived-public-train-BFS")
            labels = teacher_labels(spec)
            extra.append(dict(id=f"derived:{row['group']}:{position}", group=row["group"],
                              source_group=row.get("source_group"), spec=spec.to_dict(),
                              choice=labels["choice"].tolist(), choice_valid=labels["choice_valid"],
                              noul=labels["noul"], risk=labels["risk"].tolist(),
                              label_source="BFS-derived position on public training map"))
    destination = root / "train_augmented.jsonl"
    destination.write_text("".join(json.dumps(r) + "\n" for r in original + extra))
    info = {"original_public_expert_rows": len(original), "derived_rows": len(extra),
            "total_rows": len(original) + len(extra), "maps": len(seen_groups),
            "max_positions_per_map": max_positions_per_map, "holdout_overlap": 0,
            "sizes": {str(n): sum(r["spec"]["size"] == n for r in original + extra)
                      for n in sorted({r["spec"]["size"] for r in original + extra})}}
    write_json(root / "augmentation.json", info)
    return info


class ExpertDataset(Dataset):
    def __init__(self, path, tokenizer, max_steps=32):
        self.rows = read_jsonl(path) if isinstance(path, (str, Path)) else list(path)
        self.tokenizer, self.max_steps = tokenizer, max_steps
        if not self.rows:
            raise ValueError(f"Empty dataset: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def collate(self, rows):
        observations = []
        for r in rows:
            spec = MazeSpec.from_dict(r["spec"])
            observations.append(dict(size=spec.size, walls=spec.walls, position=spec.start,
                                     goal=spec.goal, remaining=self.max_steps, max_steps=self.max_steps))
        ids, mask = self.tokenizer.batch(observations)
        return {"input_ids": ids, "attention_mask": mask,
                "choice": torch.tensor([r["choice"] for r in rows]),
                "choice_valid": torch.tensor([r["choice_valid"] for r in rows]),
                "noul": torch.tensor([r["noul"] for r in rows]),
                "risk": torch.tensor([r["risk"] for r in rows])}
