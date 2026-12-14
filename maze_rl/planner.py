"""Differentiable full-map planning with learned traversal costs.

This is a neural planning inductive bias, not a claim that a text Transformer
spontaneously learned search. It never calls the environment BFS at inference.
Known four-neighbor geometry and the observed goal define the computation;
wall/open costs are learned and all value updates remain inside the model.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def neighbor_values(values, outside=-1000000.0):
    """At each cell, gather N/E/S/W adjacent values without toroidal wrap."""
    padded = F.pad(values, (1, 1, 1, 1), value=outside)
    return torch.stack((padded[:, :-2, 1:-1], padded[:, 1:-1, 2:],
                        padded[:, 2:, 1:-1], padded[:, 1:-1, :-2]), dim=1)


class LearnedGridPlanner(nn.Module):
    def __init__(self, iterations=64):
        super().__init__()
        if iterations < 1:
            raise ValueError("Planning iterations must be positive")
        self.iterations = iterations
        self.tile_embedding = nn.Embedding(15, 16)
        self.collision_head = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, board):
        if board.ndim != 3:
            raise ValueError("Expected [batch, height, width] board tokens")
        collision_logits = self.collision_head(self.tile_embedding(board)).squeeze(-1)
        # Collision probability is a learned cost model, never a truth mask.
        # A per-cell lower bound makes all cycles strictly costly.
        costs = 0.1 + 128.0 * collision_logits.sigmoid().pow(4)
        goal = (board == 13) | (board == 14)
        values = torch.where(goal, torch.zeros_like(costs), torch.full_like(costs, -1000000.0))
        # Max-plus value iteration. The whole computational graph can be
        # differentiated; the goal is a supplied observation, not a BFS label.
        for _ in range(self.iterations):
            next_values = neighbor_values(values - costs).amax(1)
            values = torch.where(goal, torch.zeros_like(values), next_values)
        q_values = neighbor_values(values - costs)
        agent = (board == 12) | (board == 14)
        agent_index = agent.flatten(1).float().argmax(-1)
        q = q_values.flatten(2).gather(2, agent_index[:, None, None].expand(-1, 4, 1)).squeeze(-1)
        collision = neighbor_values(collision_logits, outside=20).flatten(2).gather(
            2, agent_index[:, None, None].expand(-1, 4, 1)).squeeze(-1)
        return {"q": q, "collision_logits": collision_logits, "candidate_collision_logits": collision,
                "values": values, "costs": costs}
