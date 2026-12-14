"""Independent grid environment. BFS is a teacher/reward tool, never a policy input."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json

import numpy as np

ACTIONS = ("north", "east", "south", "west")
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class MazeSpec:
    size: int
    walls: tuple[tuple[int, int], ...]
    start: tuple[int, int]
    goal: tuple[int, int]
    source: str = "generated"

    def __post_init__(self):
        if self.size < 2:
            raise ValueError("Maze size must be at least 2")
        inside = lambda p: len(p) == 2 and all(0 <= v < self.size for v in p)
        if not all(inside(p) for p in (*self.walls, self.start, self.goal)):
            raise ValueError("Coordinates outside board")
        if self.start in self.walls or self.goal in self.walls:
            raise ValueError("Start and goal must be traversable")

    @classmethod
    def from_dict(cls, obj):
        return cls(int(obj["size"]), tuple(sorted(tuple(p) for p in obj["walls"])),
                   tuple(obj.get("start", obj.get("position"))), tuple(obj["goal"]),
                   obj.get("source", "NanoJev"))

    def to_dict(self):
        return dict(size=self.size, walls=list(self.walls), start=self.start,
                    goal=self.goal, source=self.source)

    def traversable(self, p):
        return all(0 <= x < self.size for x in p) and p not in self._wall_set

    @cached_property
    def _wall_set(self):
        return frozenset(self.walls)

    def distances(self):
        """Exact distance-to-go map, used only for labels, reward and evaluation."""
        return self._distance_map

    @cached_property
    def _distance_map(self):
        distance = {self.goal: 0}
        queue = deque([self.goal])
        while queue:
            p = queue.popleft()
            for dr, dc in DELTAS:
                q = (p[0] + dr, p[1] + dc)
                if self.traversable(q) and q not in distance:
                    distance[q] = distance[p] + 1
                    queue.append(q)
        return distance

    def group_key(self):
        """Group every position, rotation and reflection of a map/goal together."""
        return self._canonical_group

    @cached_property
    def _canonical_group(self):
        variants = []
        for reflect in (False, True):
            for turns in range(4):
                def transform(p):
                    r, c = p
                    if reflect:
                        c = self.size - 1 - c
                    for _ in range(turns):
                        r, c = c, self.size - 1 - r
                    return r, c
                variants.append(json.dumps([self.size, sorted(transform(p) for p in self.walls),
                                             transform(self.goal)], separators=(",", ":")))
        return hashlib.sha256(min(variants).encode()).hexdigest()


def teacher_labels(spec: MazeSpec, position=None):
    """Choice = uniform shortest-path actions; Score = progress/detour/collision."""
    p = spec.start if position is None else tuple(position)
    ds = spec.distances()
    costs, risks = [], []
    for dr, dc in DELTAS:
        q = p[0] + dr, p[1] + dc
        if not spec.traversable(q):
            costs.append(float("inf"))
            risks.append(2)
        else:
            costs.append(ds.get(q, float("inf")))
            risks.append(0 if q in ds and ds[q] < ds.get(p, float("inf")) else 1)
    legal = [i for i, risk in enumerate(risks) if risk < 2]
    optimal = [i for i in legal if costs[i] == min(costs[j] for j in legal)] if legal else []
    probs = np.zeros(4, dtype=np.float32)
    if optimal:
        probs[optimal] = 1.0 / len(optimal)
    return {"choice": probs, "noul": float(p in ds), "risk": np.array(risks),
            "choice_valid": bool(optimal) and p != spec.goal}


def generate_maze(rng: np.random.Generator, size=4, wall_fraction=0.25,
                  excluded_groups: set[str] | None = None, topology="random"):
    if topology == "mixed":
        topology = "corridor" if rng.random() < 0.5 else "random"
    if topology == "corridor":
        return generate_corridor_maze(rng, size, excluded_groups)
    if topology != "random":
        raise ValueError(f"Unknown maze topology: {topology}")
    excluded_groups = excluded_groups or set()
    for _ in range(10000):
        cells = [(r, c) for r in range(size) for c in range(size)]
        indices = rng.choice(len(cells), 2, replace=False)
        start, goal = (cells[int(i)] for i in indices)
        walls = tuple(p for p in cells if p not in (start, goal) and rng.random() < wall_fraction)
        spec = MazeSpec(size, tuple(sorted(walls)), start, goal)
        if start in spec.distances() and spec.group_key() not in excluded_groups:
            return spec
    raise RuntimeError("Cannot generate a solvable maze outside held-out map groups")


def generate_corridor_maze(rng, size=8, excluded_groups=None):
    """Random DFS-carved topology with long bends and dead ends.

    Layout construction uses no policy predictions. BFS is allowed here only
    to select a distant start/goal pair, not to choose the agent's actions.
    """
    if size < 5:
        return generate_maze(rng, size, .35, excluded_groups)
    excluded_groups = excluded_groups or set()
    for _ in range(1000):
        rooms = [(r, c) for r in range(1, size - 1, 2) for c in range(1, size - 1, 2)]
        origin = rooms[int(rng.integers(len(rooms)))]
        visited, free, stack = {origin}, {origin}, [origin]
        while stack:
            p = stack[-1]
            choices = [(p[0] + 2 * dr, p[1] + 2 * dc) for dr, dc in DELTAS
                       if (p[0] + 2 * dr, p[1] + 2 * dc) in rooms
                       and (p[0] + 2 * dr, p[1] + 2 * dc) not in visited]
            if not choices:
                stack.pop()
                continue
            q = choices[int(rng.integers(len(choices)))]
            visited.add(q)
            free.update([q, ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2)])
            stack.append(q)
        start = rooms[int(rng.integers(len(rooms)))]
        walls = tuple((r, c) for r in range(size) for c in range(size) if (r, c) not in free)
        probe = MazeSpec(size, walls, start, start, "generated-corridor")
        distance = probe.distances()
        far = [p for p, d in distance.items() if d >= max(4, size - 2)]
        goal = far[int(rng.integers(len(far)))] if far else max(distance, key=distance.get)
        spec = MazeSpec(size, walls, start, goal, "generated-corridor")
        if spec.start != spec.goal and spec.group_key() not in excluded_groups:
            return spec
    raise RuntimeError("Cannot generate a nonoverlapping corridor maze")


class MazeEnv:
    """Four attempted actions, collision penalty, goal termination, time truncation.

    The actor receives the grid and remaining time only. Legal moves and BFS
    labels are deliberately not included in observations or action masks.
    """
    def __init__(self, max_steps=32, shaping_coef=0.05, gamma=0.99, finite_horizon=False):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps, self.shaping_coef, self.gamma = max_steps, shaping_coef, gamma
        self.finite_horizon = finite_horizon
        self.spec = None
        self.done = True

    def reset(self, spec: MazeSpec):
        self.spec, self.position, self.steps = spec, spec.start, 0
        self.distance = spec.distances()
        self.visits = {self.position: 1}
        self.attempts = {}
        self.done = False
        return self.observation()

    def observation(self):
        return {"size": self.spec.size, "walls": self.spec.walls, "position": self.position,
                "goal": self.spec.goal, "remaining": max(0, self.max_steps - self.steps),
                "max_steps": self.max_steps,
                "neighbor_visits": [self.visits.get((self.position[0] + dr, self.position[1] + dc), 0)
                                    for dr, dc in DELTAS],
                "action_attempts": [self.attempts.get((self.position, a), 0) for a in range(4)]}

    def _potential(self, position):
        return -self.distance.get(position, self.spec.size ** 2) / self.spec.size

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before stepping a finished environment")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < 4:
            raise ValueError("Action must be an integer in [0, 4)")
        old_position = self.position
        self.attempts[(self.position, int(action))] = self.attempts.get((self.position, int(action)), 0) + 1
        dr, dc = DELTAS[action]
        q = self.position[0] + dr, self.position[1] + dc
        collision = not self.spec.traversable(q)
        if not collision:
            self.position = q
            self.visits[q] = self.visits.get(q, 0) + 1
        self.steps += 1
        terminated = self.position == self.spec.goal
        truncated = self.steps >= self.max_steps and not terminated
        reward = (1.0 if terminated else -0.02) - 0.2 * collision
        # Potential-based shaping: gamma*Phi(next)-Phi(current). Terminal Phi=0.
        next_potential = 0.0 if terminated or (truncated and self.finite_horizon) else self._potential(self.position)
        reward += self.shaping_coef * (self.gamma * next_potential - self._potential(old_position))
        self.done = terminated or truncated
        info = {"success": terminated, "collision": collision, "steps": self.steps,
                "shortest_path": self.distance.get(self.spec.start)}
        return self.observation(), float(reward), terminated, truncated, info

    def render(self):
        grid = [["#" if (r, c) in self.spec.walls else "." for c in range(self.spec.size)]
                for r in range(self.spec.size)]
        grid[self.spec.goal[0]][self.spec.goal[1]] = "G"
        grid[self.position[0]][self.position[1]] = "A" if self.position != self.spec.goal else "@"
        return "\n".join("".join(row) for row in grid)
