"""Core multi-player Tileman (territory capture) engine.

Rules (paper.io / tileman.io style):
  * The map is a grid. Every player owns a territory and moves one cell per tick
    in its current direction (it cannot reverse onto itself).
  * Outside its territory a player leaves a *trail*. When it gets back into its
    territory, the trail and every cell it encloses become its territory
    (enemy territory included).
  * A player dies when it leaves the map, touches its own trail, has its trail
    crossed by another player, collides head-on with another player, or (optional)
    loses all of its territory. A dead player's territory and trail vanish.

Coordinates are (row, col). Directions: 0=up, 1=right, 2=down, 3=left.
Cell values in ``owner`` / ``trail`` are ``player_id + 1`` (0 = empty).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .config import GameConfig

DIRS = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=np.int64)
UP, RIGHT, DOWN, LEFT = range(4)
STOP = -1  # direction value meaning "stay on the current tile this tick"
_FOUR = ndimage.generate_binary_structure(2, 1)


def turn(direction: int, relative_action: int) -> int:
    """Relative action: 0=turn left, 1=straight, 2=turn right."""
    return (direction + (relative_action - 1)) % 4


@dataclass
class Player:
    pid: int
    pos: tuple[int, int] = (0, 0)
    direction: int = UP
    alive: bool = False
    trail: list[tuple[int, int]] = field(default_factory=list)
    kills: int = 0
    respawn_timer: int = 0
    age: int = 0

    @property
    def code(self) -> int:
        return self.pid + 1


@dataclass
class StepEvents:
    """What happened to each player during one tick."""

    died: dict[int, str] = field(default_factory=dict)       # pid -> cause
    killer: dict[int, int] = field(default_factory=dict)     # victim -> killer
    captured: dict[int, int] = field(default_factory=dict)   # pid -> tiles gained
    respawned: list[int] = field(default_factory=list)


class TilemanGame:
    def __init__(self, n_players: int, config: GameConfig | None = None,
                 rng: np.random.Generator | None = None):
        self.cfg = config or GameConfig()
        self.H, self.W = self.cfg.height, self.cfg.width
        self.rng = rng or np.random.default_rng()
        self.n_players = n_players
        self.owner = np.zeros((self.H, self.W), dtype=np.int16)
        self.trail = np.zeros((self.H, self.W), dtype=np.int16)
        self.players = [Player(pid=i) for i in range(n_players)]
        self.tick = 0

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        self.owner.fill(0)
        self.trail.fill(0)
        self.tick = 0
        for p in self.players:
            p.kills = 0
            p.alive = False
            self.spawn(p)

    def spawn(self, p: Player) -> bool:
        r = self.cfg.spawn_radius
        margin = r + 2
        for _ in range(200):
            y = int(self.rng.integers(margin, self.H - margin))
            x = int(self.rng.integers(margin, self.W - margin))
            area = (slice(y - r - 1, y + r + 2), slice(x - r - 1, x + r + 2))
            if self.owner[area].any() or self.trail[area].any():
                continue
            if any(o.alive and abs(o.pos[0] - y) + abs(o.pos[1] - x) < 2 * r + 3
                   for o in self.players if o is not p):
                continue
            self.owner[y - r:y + r + 1, x - r:x + r + 1] = p.code
            p.pos = (y, x)
            p.direction = int(self.rng.integers(4))
            p.alive = True
            p.trail = []
            p.respawn_timer = 0
            p.age = 0
            return True
        return False

    # ------------------------------------------------------------- queries
    def territory(self, pid: int) -> int:
        return int(np.count_nonzero(self.owner == pid + 1))

    def territory_counts(self) -> np.ndarray:
        counts = np.bincount(self.owner.ravel(), minlength=self.n_players + 1)
        return counts[1:self.n_players + 1]

    def in_bounds(self, y: int, x: int) -> bool:
        return 0 <= y < self.H and 0 <= x < self.W

    # ---------------------------------------------------------------- core
    def step(self, directions: dict[int, int]) -> StepEvents:
        """Advance one tick. ``directions`` maps pid -> absolute direction, or
        ``STOP`` to stay in place."""
        ev = StepEvents()
        self.tick += 1
        alive = [p for p in self.players if p.alive]

        # 1. update directions (reversal is ignored) and compute targets
        targets: dict[int, tuple[int, int]] = {}
        for p in alive:
            d = directions.get(p.pid, p.direction)
            p.age += 1
            if d == STOP:          # idle: the player does not move this tick
                continue
            if d != (p.direction + 2) % 4:
                p.direction = d
            dy, dx = DIRS[p.direction]
            targets[p.pid] = (p.pos[0] + int(dy), p.pos[1] + int(dx))

        dead: dict[int, str] = {}
        # 2. walls
        for pid, (y, x) in targets.items():
            if not self.in_bounds(y, x):
                dead[pid] = "wall"

        # 3. head-on collisions (same target cell, or swapping cells)
        movers = [pid for pid in targets if pid not in dead]
        cell_users: dict[tuple[int, int], list[int]] = {}
        for pid in movers:
            cell_users.setdefault(targets[pid], []).append(pid)
        for cell, users in cell_users.items():
            if len(users) > 1:
                self._resolve_head_on(users, cell, dead)
        for i, a in enumerate(movers):
            for b in movers[i + 1:]:
                if targets[a] == self.players[b].pos and targets[b] == self.players[a].pos:
                    self._resolve_head_on([a, b], targets[a], dead)

        # 4. trail hits (against the trail map as it was at the start of the tick)
        for pid in movers:
            if pid in dead:
                continue
            y, x = targets[pid]
            t = int(self.trail[y, x])
            if t == 0:
                continue
            victim = t - 1
            if victim == pid:
                dead[pid] = "self"
            elif self.players[victim].alive and victim not in dead:
                dead[victim] = "killed"
                ev.killer[victim] = pid
                self.players[pid].kills += 1

        # 5. move survivors, extend trails / capture
        for pid in movers:
            if pid in dead:
                continue
            p = self.players[pid]
            y, x = targets[pid]
            p.pos = (y, x)
            if self.owner[y, x] == p.code:
                if p.trail:
                    ev.captured[pid] = self._capture(p)
            else:
                self.trail[y, x] = p.code
                p.trail.append((y, x))

        # 6. remove dead players
        for pid, cause in dead.items():
            self._kill(self.players[pid])
            ev.died[pid] = cause

        # 7. players whose whole base was eaten
        if self.cfg.zero_territory_kills and ev.captured:
            counts = self.territory_counts()
            for p in self.players:
                if p.alive and counts[p.pid] == 0:
                    attacker = next(iter(ev.captured))
                    ev.killer[p.pid] = attacker
                    self.players[attacker].kills += 1
                    self._kill(p)
                    ev.died[p.pid] = "eaten"
        return ev

    def _resolve_head_on(self, users: list[int], cell, dead: dict[int, str]) -> None:
        if self.cfg.head_on_both_die:
            for pid in users:
                dead.setdefault(pid, "head_on")
            return
        # alternative rule: a player standing on its own territory survives
        safe = [pid for pid in users if self.owner[cell] == pid + 1]
        for pid in users:
            if pid not in safe:
                dead.setdefault(pid, "head_on")

    def _capture(self, p: Player) -> int:
        code = p.code
        before = int(np.count_nonzero(self.owner == code))
        for (y, x) in p.trail:
            if self.trail[y, x] == code:
                self.trail[y, x] = 0
            self.owner[y, x] = code
        p.trail = []
        # fill every region that is not connected to the map border
        mine = self.owner == code
        ys, xs = np.nonzero(mine)
        y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, self.H)
        x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, self.W)
        sub = ~mine[y0:y1, x0:x1]
        labels, n = ndimage.label(sub, structure=_FOUR)
        if n:
            border = np.unique(np.concatenate([
                labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
            # Anything touching the window edge is outside: either it touches the
            # map border (walls never close a loop) or the 1-cell padding.
            enclosed = sub & ~np.isin(labels, border)
            self.owner[y0:y1, x0:x1][enclosed] = code
        return int(np.count_nonzero(self.owner == code)) - before

    def _kill(self, p: Player) -> None:
        if not p.alive:
            return
        p.alive = False
        self.owner[self.owner == p.code] = 0
        self.trail[self.trail == p.code] = 0
        p.trail = []
        p.respawn_timer = self.cfg.respawn_delay

    def respawn_dead(self, pids) -> list[int]:
        out = []
        for pid in pids:
            p = self.players[pid]
            if p.alive:
                continue
            p.respawn_timer -= 1
            if p.respawn_timer <= 0 and self.spawn(p):
                out.append(pid)
        return out
