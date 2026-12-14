"""Strict, checksum-verified transfer of official MiniMind2-Small parameters."""
import hashlib
import json
from pathlib import Path
import urllib.request

import torch


def pretrained_manifest():
    return json.loads((Path(__file__).resolve().parents[1] /
                       "third_party/minimind/PRETRAINED.json").read_text())


def download_backbone(destination):
    info = pretrained_manifest()
    destination = Path(destination)
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == info["sha256"]:
        return info
    url = f"https://huggingface.co/{info['repository']}/resolve/{info['revision']}/{info['file']}"
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError("Official pretrained checkpoint SHA256 mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    temporary.write_bytes(data)
    temporary.replace(destination)
    return info


def initialize_backbone(model, path):
    from safetensors.torch import load_file
    info = pretrained_manifest()
    if model.preset != "26m" or model.attention_style != "minimind2":
        raise ValueError("Official MiniMind2-Small requires preset 26m and attention_style minimind2")
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Pretrained weights do not match the pinned official checkpoint")
    original = load_file(str(path))
    backbone = {k.removeprefix("model."): v for k, v in original.items() if k.startswith("model.")}
    # No ignored missing layers or shape-based partial loading is permitted.
    model.backbone.load_state_dict(backbone, strict=True)
    # The text token meanings do not match our structured grid vocabulary.
    # Reinitialize only the explicitly used structured rows; transfer all
    # Transformer layers and preserve the remaining official embedding rows.
    used = [3, *range(10, 15), *range(102, 133), *range(200, 233),
            *range(300, 365), *range(400, 465), *range(500, 517), *range(600, 617)]
    with torch.no_grad():
        indices = torch.tensor(used, device=model.backbone.embed_tokens.weight.device)
        model.backbone.embed_tokens.weight[indices] = torch.randn(
            len(used), model.config.hidden_size, device=indices.device) * 0.02
    return {**info, "strict_backbone_import": True, "attention_style": "minimind2",
            "structured_embedding_rows_reinitialized": len(used),
            "loaded_backbone_parameters": sum(v.numel() for v in backbone.values()),
            "preserved_pretrained_parameters": sum(v.numel() for v in backbone.values()) -
                                               len(used) * model.config.hidden_size}
