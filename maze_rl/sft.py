"""Supervised pretraining of Choice, Noul, Score and an initial Critic."""
from pathlib import Path
import json
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import ExpertDataset, write_json
from .model import DecisionModel
from .utils import (append_log, metadata, require_fresh_output, save_checkpoint, setup)


def supervised_loss(output, batch):
    # Public expert may have multiple equally optimal choices: use soft targets.
    ce = -(batch["choice"] * output["choice_logits"].log_softmax(-1)).sum(-1)
    valid = batch["choice_valid"].float()
    actor_loss = (ce * valid).sum() / valid.sum().clamp_min(1)
    noul_loss = F.binary_cross_entropy_with_logits(output["noul_logits"], batch["noul"])
    risk_loss = F.cross_entropy(output["risk_logits"].flatten(0, 1), batch["risk"].flatten())
    # The Critic starts at zero, rather than equating reachability with return.
    value_loss = 0.01 * output["value"].square().mean()
    loss = actor_loss + 0.5 * noul_loss + 0.5 * risk_loss + value_loss
    if "planner_collision_logits" in output:
        # Fully observed training geometry supervises a learned perception/cost
        # function. True wall labels never become a policy action mask.
        loss = loss + F.binary_cross_entropy_with_logits(output["planner_collision_logits"],
                                                        output["planner_wall_targets"])
    return loss


@torch.no_grad()
def validation_loss(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model(batch["input_ids"], batch["attention_mask"])
        total += supervised_loss(output, batch).item() * len(batch["input_ids"])
        count += len(batch["input_ids"])
    return total / count


def train_sft(config, output_dir, device="auto", data_dir="data/processed"):
    require_fresh_output(output_dir)
    device = setup(config["seed"], device, config.get("threads", 4))
    model = DecisionModel(config["model"], config["max_size"], config.get("encoding", "grid"),
                          config.get("attention_style", "minimind3"), config.get("planner_iterations", 64)).to(device)
    initialization = "random MiniMind architecture; no pretrained language weights"
    if config.get("backbone_weights"):
        from .pretrained import initialize_backbone
        initialization = initialize_backbone(model, config["backbone_weights"])
    train_path = "train_augmented.jsonl" if config.get("augment_positions") else "train.jsonl"
    train = ExpertDataset(Path(data_dir) / train_path, model.tokenizer, config["max_steps"])
    dev = ExpertDataset(Path(data_dir) / "dev.jsonl", model.tokenizer, config["max_steps"])
    generator = torch.Generator().manual_seed(config["seed"])
    sampler = None
    if config.get("balance_sft_sizes"):
        counts = {size: sum(r["spec"]["size"] == size for r in train.rows)
                  for size in {r["spec"]["size"] for r in train.rows}}
        sampler = WeightedRandomSampler([1.0 / counts[r["spec"]["size"]] for r in train.rows],
                                         len(train), replacement=True, generator=generator)
    loader = DataLoader(train, batch_size=config["sft_batch_size"], shuffle=sampler is None,
                        sampler=sampler, collate_fn=train.collate, generator=generator)
    dev_loader = DataLoader(dev, batch_size=config["sft_batch_size"], collate_fn=dev.collate)
    if model.encoding == "planner":
        planner_ids = {id(p) for p in model.planner.parameters()}
        optimizer = torch.optim.AdamW([
            {"params": [p for p in model.parameters() if id(p) not in planner_ids]},
            {"params": model.planner.parameters(), "lr": config.get("planner_lr", 0.003)}
        ], lr=config["sft_lr"], weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["sft_lr"], weight_decay=0.01)
    output = Path(output_dir)
    metadata(config, output, stage="sft", parameters=sum(p.numel() for p in model.parameters()),
             initialization=initialization, train_rows=len(train),
             data_provenance=json.loads((Path(data_dir) / "provenance.json").read_text()))
    best, start, step = float("inf"), time.monotonic(), 0
    while step < config["sft_steps"]:
        for batch in loader:
            model.train()
            step += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            output_heads = model(batch["input_ids"], batch["attention_mask"])
            loss = supervised_loss(output_heads, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SFT loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % config["sft_eval_every"] == 0 or step == config["sft_steps"]:
                dev_loss = validation_loss(model, dev_loader, device)
                record = {"step": step, "train_loss": loss.item(), "dev_loss": dev_loss,
                          "elapsed_seconds": time.monotonic() - start}
                append_log(output / "train.jsonl", record)
                print(record, flush=True)
                if dev_loss < best:
                    best = dev_loss
                    save_checkpoint(output / "best.pt", model, stage="sft", step=step,
                                    config=config, dev_loss=dev_loss)
            if step >= config["sft_steps"]:
                break
    save_checkpoint(output / "last.pt", model, optimizer, stage="sft", step=step, config=config)
    write_json(output / "summary.json", {"steps": step, "best_dev_loss": best,
                                        "elapsed_seconds": time.monotonic() - start})
    return output / "best.pt"
