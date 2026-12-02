"""Scripted opponents: loop-drawing bots with basic safety and optional hunting."""
from __future__ import annotations

from collections import deque

import numpy as np

from .game import DIRS, TilemanGame, Player


def _bfs_first_step(game: TilemanGame, p: Player, goal_mask: np.ndarray,
                    max_nodes: int = 4000) -> int | None:
    """Shortest path (avoiding walls and own trail, no reversal on the first
    move) from p.pos to any cell in ``goal_mask``. Returns the first direction."""
    H, W = game.H, game.W
    sy, sx = p.pos
    blocked = game.trail == p.code
    seen = np.zeros((H, W), dtype=bool)
    seen[sy, sx] = True
    q: deque = deque()
    back = (p.direction + 2) % 4
    for d in range(4):
        if d == back:
            continue
        y, x = sy + int(DIRS[d][0]), sx + int(DIRS[d][1])
        if 0 <= y < H and 0 <= x < W and not blocked[y, x] and not seen[y, x]:
            if goal_mask[y, x]:
                return d
            seen[y, x] = True
            q.append((y, x, d))
    nodes = 0
    while q and nodes < max_nodes:
        y, x, first = q.popleft()
        nodes += 1
        for d in range(4):
            ny, nx = y + int(DIRS[d][0]), x + int(DIRS[d][1])
            if 0 <= ny < H and 0 <= nx < W and not seen[ny, nx] and not blocked[ny, nx]:
                if goal_mask[ny, nx]:
                    return first
                seen[ny, nx] = True
                q.append((ny, nx, first))
    return None


def _safe(game: TilemanGame, p: Player, d: int) -> bool:
    y, x = p.pos[0] + int(DIRS[d][0]), p.pos[1] + int(DIRS[d][1])
    return game.in_bounds(y, x) and game.trail[y, x] != p.code


class LoopBot:
    """Leaves its base, draws a rectangle-ish loop, and comes back.

    Returns early when an enemy head gets close to its trail. With probability
    ``aggression`` it chases enemy trails that are within reach.
    """

    def __init__(self, pid: int, rng: np.random.Generator,
                 aggression: float = 0.3, max_side: int = 10):
        self.pid = pid
        self.rng = rng
        self.aggression = aggression
        self.max_side = max_side
        self.plan: list[int] = []
        self.mode = "home"

    def reset(self) -> None:
        self.plan = []
        self.mode = "home"

    def _new_plan(self, p: Player) -> None:
        a = int(self.rng.integers(2, self.max_side + 1))
        b = int(self.rng.integers(2, self.max_side + 1))
        side = 1 if self.rng.random() < 0.5 else -1
        d0 = p.direction if self.rng.random() < 0.6 else (p.direction + side) % 4
        d1 = (d0 + side) % 4
        d2 = (d1 + side) % 4
        self.plan = [d0] * a + [d1] * b + [d2] * (a + 2)

    def act(self, game: TilemanGame) -> int:
        p = game.players[self.pid]
        home = game.owner == p.code
        at_home = bool(home[p.pos])
        if at_home and not p.trail:
            if self.mode != "out" or not self.plan:
                self._new_plan(p)
                self.mode = "out"

        # threat: enemy head close to our trail/head -> go home now
        if p.trail:
            threat = self._enemy_distance(game, p)
            if threat <= max(3, len(p.trail) // 3):
                self.mode = "return"

        if self.mode == "out" and self.rng.random() < self.aggression:
            d = self._hunt(game, p)
            if d is not None:
                return d

        if self.mode == "out" and self.plan:
            d = self.plan.pop(0)
            if d == (p.direction + 2) % 4:
                d = p.direction
            if _safe(game, p, d):
                return d
            self.mode = "return"
        if p.trail and (self.mode == "return" or not self.plan):
            self.mode = "return"
            d = _bfs_first_step(game, p, home)
            if d is not None:
                return d
        # wander safely (inside base or as fallback)
        if at_home and not p.trail:
            self.mode = "out"
            self._new_plan(p)
        options = [d for d in range(4) if d != (p.direction + 2) % 4 and _safe(game, p, d)]
        if not options:
            return p.direction
        if p.direction in options and self.rng.random() < 0.7:
            return p.direction
        return int(self.rng.choice(options))

    def _enemy_distance(self, game: TilemanGame, p: Player) -> int:
        best = 10 ** 9
        cells = p.trail[-30:] + [p.pos]
        for o in game.players:
            if o.alive and o.pid != p.pid:
                for (y, x) in cells[::2]:
                    best = min(best, abs(o.pos[0] - y) + abs(o.pos[1] - x))
        return best

    def _hunt(self, game: TilemanGame, p: Player) -> int | None:
        enemy_trail = (game.trail != 0) & (game.trail != p.code)
        if not enemy_trail.any():
            return None
        y, x = p.pos
        r = 6
        win = enemy_trail[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        if not win.any():
            return None
        return _bfs_first_step(game, p, enemy_trail, max_nodes=300)
