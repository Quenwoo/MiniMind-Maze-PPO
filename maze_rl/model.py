"""MiniMind backbone with typed Jev-style decision heads, without token decoding."""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from third_party.minimind.model_minimind import MiniMindConfig, MiniMindModel
from .env import ACTIONS

PRESETS = {
    # Dense MiniMind-small: 512 hidden, 8 layers, GQA 8:2, SwiGLU 1408.
    "26m": dict(hidden_size=512, num_hidden_layers=8, num_attention_heads=8,
                num_key_value_heads=2, intermediate_size=1408),
    "64m": dict(hidden_size=768, num_hidden_layers=8, num_attention_heads=8,
                num_key_value_heads=4, intermediate_size=2432),
    "tiny": dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, intermediate_size=192),
}


class GridTokenizer:
    """Lossless structured state tokens. No expert distances/actions in inputs.

    PAD=0, wall=10, open=11, agent=12, goal=13, at-goal=14,
    board size=100+n, remaining-time bin=200+b, readout=3.
    Retain MiniMind's 6400-entry embedding table, including unused LM entries.
    The structured vocabulary is new; this is not the upstream text tokenizer.
    """
    def __init__(self, max_size=8, encoding="grid"):
        if not 2 <= max_size <= 32:
            raise ValueError("max_size must be between 2 and 32")
        self.max_size = max_size
        if encoding not in ("grid", "local", "planner"):
            raise ValueError("encoding must be grid, local or planner")
        self.encoding = encoding

    def max_length(self, sizes=None):
        if self.encoding == "planner":
            return 38 + self.max_size ** 2
        return 38 if self.encoding == "local" else max(sizes or [self.max_size]) ** 2 + 3

    def encode(self, obs):
        n = obs["size"]
        if n > self.max_size:
            raise ValueError(f"Board size {n} exceeds configured {self.max_size}")
        walls = set(map(tuple, obs["walls"]))
        position, goal = tuple(obs["position"]), tuple(obs["goal"])
        if self.encoding in ("local", "planner"):
            # Egocentric 5x5 geometry has identical token positions at every
            # board size. It contains no BFS distance or optimal action target.
            tokens = [100 + n, 300 + max(-32, min(32, goal[0] - position[0])) + 32,
                      400 + max(-32, min(32, goal[1] - position[1])) + 32]
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    p = position[0] + dr, position[1] + dc
                    tokens.append(10 if not all(0 <= x < n for x in p) or p in walls
                                  else 14 if p == position == goal else 12 if p == position
                                  else 13 if p == goal else 11)
            # Planner mode is memory-free by construction, even if callers
            # accidentally provide environment visit/attempt history.
            visits = [0] * 4 if self.encoding == "planner" else obs.get("neighbor_visits", [0] * 4)
            attempts = [0] * 4 if self.encoding == "planner" else obs.get("action_attempts", [0] * 4)
            tokens.extend(500 + min(16, int(v)) for v in visits)
            tokens.extend(600 + min(16, int(v)) for v in attempts)
            tokens.extend([200 + min(32, max(0, round(32 * obs.get("remaining", 32) /
                                                     obs.get("max_steps", 32)))), 3])
            if self.encoding == "planner":
                for r in range(self.max_size):
                    for c in range(self.max_size):
                        p = r, c
                        tokens.append(10 if r >= n or c >= n or p in walls
                                      else 14 if p == position == goal else 12 if p == position
                                      else 13 if p == goal else 11)
            return tokens
        tokens = [100 + n]
        for r in range(n):
            for c in range(n):
                p = r, c
                tokens.append(14 if p == position == goal else 12 if p == position
                              else 13 if p == goal else 10 if p in walls else 11)
        remaining = obs.get("remaining", obs.get("max_steps", 32))
        max_steps = obs.get("max_steps", 32)
        tokens.extend([200 + min(32, max(0, round(32 * remaining / max_steps))), 3])
        return tokens

    def batch(self, observations, device="cpu"):
        encoded = [self.encode(obs) for obs in observations]
        length = max(map(len, encoded))
        ids = torch.zeros(len(encoded), length, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, tokens in enumerate(encoded):
            ids[i, :len(tokens)] = torch.tensor(tokens, device=device)
            mask[i, :len(tokens)] = 1
        return ids, mask


class DecisionModel(nn.Module):
    def __init__(self, preset="26m", max_size=8, encoding="grid", attention_style="minimind3",
                 planner_iterations=64):
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset: {preset}")
        self.preset, self.max_size, self.encoding = preset, max_size, encoding
        if attention_style not in ("minimind2", "minimind3"):
            raise ValueError("Unsupported attention style")
        self.attention_style = attention_style
        self.planner_iterations = planner_iterations
        self.tokenizer = GridTokenizer(max_size, encoding)
        self.config = MiniMindConfig(**PRESETS[preset], vocab_size=6400,
                                     max_position_embeddings=38 if encoding == "planner" else self.tokenizer.max_length(),
                                     dropout=0.0, use_moe=False)
        # Reuse upstream RMSNorm/RoPE/GQA/SwiGLU/causal Transformer directly.
        self.backbone = MiniMindModel(self.config)
        if attention_style == "minimind2":
            # Official MiniMind2-Small has no Q/K RMSNorm. This restores its
            # attention computation and allows an exact, strict weight import.
            for block in self.backbone.layers:
                block.self_attn.q_norm = nn.Identity()
                block.self_attn.k_norm = nn.Identity()
        h = self.config.hidden_size
        self.action_embeddings = nn.Embedding(4, h)
        self.choice_query = nn.Linear(h, h, bias=False)
        self.noul_head = nn.Linear(h, 1)
        # Critic estimates expected discounted return, distinct from Noul.
        self.value_head = nn.Linear(h, 1)
        self.risk_head = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 3))
        if encoding in ("local", "planner"):
            self.geometry_choice = nn.Linear(h, 1, bias=False)
        if encoding == "planner":
            from .planner import LearnedGridPlanner
            self.planner = LearnedGridPlanner(planner_iterations)
            self.plan_risk = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 3))
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask=None, candidates=None):
        if attention_mask is None:
            attention_mask = input_ids.ne(0).long()
        backbone_ids = input_ids[:, :38] if self.encoding == "planner" else input_ids
        backbone_mask = attention_mask[:, :38] if self.encoding == "planner" else attention_mask
        hidden, _, _ = self.backbone(backbone_ids, attention_mask=backbone_mask)
        last = backbone_mask.sum(-1) - 1
        state = hidden[torch.arange(len(hidden), device=hidden.device), last]
        if candidates is None:
            candidates = torch.arange(4, device=hidden.device).expand(len(hidden), -1)
        if candidates.ndim != 2 or candidates.shape[0] != len(hidden) or candidates.shape[1] < 1:
            raise ValueError("candidates must have shape [batch, nonempty candidate count]")
        if (candidates < 0).any() or (candidates >= 4).any():
            raise ValueError("Unknown candidate action")
        if candidates.sort(-1).values.diff(dim=-1).eq(0).any():
            raise ValueError("Candidate actions must be distinct")
        actions = self.action_embeddings(candidates)
        # Actor: one shared score function handles reordered/subset candidates.
        choice = (self.choice_query(state)[:, None] * actions).sum(-1) / state.shape[-1] ** 0.5
        risk_actions = actions
        if self.encoding in ("local", "planner"):
            # Candidate-specific *observed* destination tile, not legal-action
            # truth or BFS. This shares the same learned wall/open/goal mapping
            # across sizes, candidate permutations and global map layouts.
            indices = torch.tensor([10, 16, 20, 14], device=input_ids.device)
            neighbor_ids = input_ids[:, indices].gather(1, candidates)
            geometry = self.backbone.embed_tokens(neighbor_ids)
            geometry = nn.functional.layer_norm(geometry, (geometry.shape[-1],))
            choice = choice + self.geometry_choice(geometry).squeeze(-1)
            risk_actions = nn.functional.layer_norm(actions, (actions.shape[-1],)) + geometry
        risks = self.risk_head(torch.cat([state[:, None].expand_as(actions), risk_actions], -1))
        output = {"choice_logits": choice, "noul_logits": self.noul_head(state).squeeze(-1),
                  "risk_logits": risks, "value": self.value_head(state).squeeze(-1)}
        if self.encoding == "planner":
            board = input_ids[:, 38:38 + self.max_size ** 2].reshape(-1, self.max_size, self.max_size)
            plan = self.planner(board)
            q = plan["q"].gather(1, candidates)
            centered_q = (plan["q"] - plan["q"].amax(-1, keepdim=True)).clamp(-32, 0).gather(1, candidates)
            # Small learned Actor residual plus an internal learned-cost plan.
            # Planning is an explicit architecture addition, not external BFS.
            output["choice_logits"] = 0.25 * choice.tanh() + centered_q
            collisions = plan["candidate_collision_logits"].gather(1, candidates)
            features = torch.stack([centered_q / 8, collisions.sigmoid(), q.clamp(-128, 0) / 128], -1)
            output["risk_logits"] = risks + self.plan_risk(features)
            output["planner_collision_logits"] = plan["collision_logits"]
            output["planner_wall_targets"] = board.eq(10).float()
        return output

    @torch.no_grad()
    def predict(self, observations, candidates=None):
        self.eval()
        device = next(self.parameters()).device
        ids, mask = self.tokenizer.batch(observations, device)
        candidate_tensor = None if candidates is None else torch.tensor(candidates, device=device)
        output = self(ids, mask, candidate_tensor)
        choice = output["choice_logits"].softmax(-1).cpu().tolist()
        noul = output["noul_logits"].sigmoid().cpu().tolist()
        risk = output["risk_logits"].softmax(-1).cpu()
        expected = (risk * torch.arange(3)).sum(-1).tolist()
        risk = risk.tolist()
        candidates = candidates or [list(range(4)) for _ in observations]
        return [{"Choice": {ACTIONS[a]: p for a, p in zip(cs, ps)}, "Noul": n,
                 "Score": {ACTIONS[a]: {"probabilities": r, "expected_level": e}
                           for a, r, e in zip(cs, rs, es)}}
                for cs, ps, n, rs, es in zip(candidates, choice, noul, risk, expected)]


def policy_distribution(output, risk_coef=0.0, threshold=0.5, frozen_adjustment=None,
                        exploration_adjustment=None):
    """Risk-constrained behavior policy; store adjustment with each PPO rollout.

    A frozen rollout adjustment is essential: recalculating the discrete risk
    mask during optimization changes support and invalidates old/new ratios.
    No geometric oracle is consulted to choose actions.
    """
    logits = output["choice_logits"]
    if frozen_adjustment is None:
        adjustment = torch.zeros_like(logits)
        if risk_coef > 0:
            risk = output["risk_logits"].detach().softmax(-1)
            expected = (risk * torch.arange(3, device=logits.device)).sum(-1)
            blocked = risk[..., 2] >= threshold
            all_blocked = blocked.all(-1)
            if all_blocked.any():
                rows = torch.where(all_blocked)[0]
                blocked[rows, expected[rows].argmin(-1)] = False
            adjustment = (-risk_coef * expected).masked_fill(blocked, -1e9)
        if exploration_adjustment is not None:
            adjustment = adjustment + exploration_adjustment
    else:
        adjustment = frozen_adjustment
    return Categorical(logits=logits + adjustment), adjustment


def memory_adjustment(observations, coefficient, device="cpu"):
    """Only experienced visitation/attempt counts; no map oracle or search."""
    visits = torch.tensor([obs.get("neighbor_visits", [0] * 4) for obs in observations],
                          dtype=torch.float32, device=device)
    attempts = torch.tensor([obs.get("action_attempts", [0] * 4) for obs in observations],
                            dtype=torch.float32, device=device)
    return -coefficient * (visits.log1p() + 0.5 * attempts.log1p())
