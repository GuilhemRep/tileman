"""What the agent knows and remembers, and the safety shield.

Used identically by the simulator env and the browser bridge. Each tick it is
fed only what a player can see: the screen-aligned patch around the head, the
dead-reckoned position (integrated from our own moves) and the heading. From
that it keeps:

* a **memory map** of everything seen so far (own land, own trail, walls, ...),
  updated on every capture, so the agent knows where home is even when it is
  far outside the small view window;
* the **trail** walked since leaving home, the exit point, the last actions;
* a **shield** that turns the situation into an action mask:
    - never step onto a wall or our own trail, never step into a spot from
      which home can no longer be reached (no tail biting, no self-trapping);
    - under threat (a visible enemy head can reach our trail about as fast as
      we can get home): if we get home strictly first, we must take a
      shortest path home and close the loop;
    - otherwise we must attack: head for the nearest visible enemy trail;
    - idling is only allowed at home.

The policy network chooses among the allowed actions.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy import ndimage

from .config import AgentStateConfig
from .observation import (ENEMY_HEAD, ENEMY_LAND, ENEMY_TRAIL, N_CHANNELS, OWN_LAND,
                          OWN_TRAIL, WALL)

# memory map cell codes
M_UNKNOWN, M_EMPTY, M_WALL, M_OWN, M_TRAIL, M_ENEMY, M_ENEMY_TRAIL = range(7)
# relative actions
A_LEFT, A_STRAIGHT, A_RIGHT, A_IDLE = range(4)
N_ACTIONS = 4
ACTION_NAMES = ["left", "straight", "right", "idle"]
DY = (-1, 0, 1, 0)
DX = (0, 1, 0, -1)
BIG = 10 ** 6
_FOUR = ndimage.generate_binary_structure(2, 1)

N_MEMORY_CHANNELS = 3      # remembered own land, own trail, walls (coarse)
N_VEC_SCALARS = 12


def turn(direction: int, action: int) -> int:
    return (direction + (action - 1)) % 4


def rotate_vec(dy: float, dx: float, heading: int) -> tuple[float, float]:
    """World/screen vector -> egocentric frame (agent faces up)."""
    for _ in range(heading):
        dy, dx = -dx, dy
    return dy, dx


def dilate4(m: np.ndarray) -> np.ndarray:
    out = m.copy()
    out[1:] |= m[:-1]
    out[:-1] |= m[1:]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out


def geodesic(free: np.ndarray, sources: np.ndarray, max_iter: int) -> np.ndarray:
    """Distance (4-connected steps through ``free`` cells) to ``sources``."""
    dist = np.full(free.shape, BIG, np.int32)
    seen = sources.copy()
    dist[seen] = 0
    frontier = seen
    for k in range(1, max_iter + 1):
        grow = dilate4(frontier) & free & ~seen
        if not grow.any():
            break
        dist[grow] = k
        seen |= grow
        frontier = grow
    return dist


class AgentState:
    def __init__(self, cfg: AgentStateConfig | None = None):
        self.cfg = cfg or AgentStateConfig()
        self.map = np.zeros((self.cfg.map_size, self.cfg.map_size), np.int8)
        self.reset((0, 0), 0)

    # ------------------------------------------------------------------
    def reset(self, pos: tuple[int, int], heading: int) -> None:
        self.map.fill(M_UNKNOWN)
        self.off = self.cfg.map_size // 2 - np.array(pos)
        self.pos = tuple(pos)
        self.heading = heading
        self.trail: list[tuple[int, int]] = []
        self.exit_pos = tuple(pos)
        self.steps_out = 0
        self.history: deque = deque(maxlen=self.cfg.history)
        self.stopped = False
        self.info: dict = {}
        self.tick = 0
        self.seen_enemies: list[tuple[int, int, int]] = []   # (y, x, tick seen)

    def _idx(self, pos):
        return int(pos[0] + self.off[0]), int(pos[1] + self.off[1])

    def _write_patch(self, patch: np.ndarray) -> None:
        R = patch.shape[1] // 2
        cy, cx = self._idx(self.pos)
        codes = np.full(patch.shape[1:], M_EMPTY, np.int8)
        codes[patch[ENEMY_LAND] > 0.5] = M_ENEMY
        codes[patch[ENEMY_TRAIL] > 0.5] = M_ENEMY_TRAIL
        codes[patch[OWN_LAND] > 0.5] = M_OWN
        codes[patch[OWN_TRAIL] > 0.5] = M_TRAIL
        codes[patch[WALL] > 0.5] = M_WALL
        y0, x0 = cy - R, cx - R
        H = self.cfg.map_size
        sy0, sx0 = max(0, -y0), max(0, -x0)
        sy1 = patch.shape[1] - max(0, y0 + patch.shape[1] - H)
        sx1 = patch.shape[2] - max(0, x0 + patch.shape[2] - H)
        self.map[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = codes[sy0:sy1, sx0:sx1]
        # our own trail is authoritative from the walked path
        for p in self.trail:
            self.map[self._idx(p)] = M_TRAIL

    def _capture(self) -> None:
        ys = [self._idx(p)[0] for p in self.trail]
        xs = [self._idx(p)[1] for p in self.trail]
        for p in self.trail:
            self.map[self._idx(p)] = M_OWN
        self.trail = []
        # fill enclosed regions inside the bounding box of the loop (and of the
        # own land it touches, which may extend the enclosure)
        y0, y1 = max(min(ys) - 1, 0), min(max(ys) + 2, self.cfg.map_size)
        x0, x1 = max(min(xs) - 1, 0), min(max(xs) + 2, self.cfg.map_size)
        sub = self.map[y0:y1, x0:x1] != M_OWN
        labels, n = ndimage.label(sub, structure=_FOUR)
        if n:
            border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0],
                                               labels[:, -1]]))
            enclosed = sub & ~np.isin(labels, border)
            self.map[y0:y1, x0:x1][enclosed] = M_OWN

    # ------------------------------------------------------------------
    def update(self, patch: np.ndarray, pos, heading: int, last_action: int | None,
               stopped: bool = False) -> dict:
        """Feed one tick. ``patch`` is screen-aligned (north up), ``pos`` the
        dead-reckoned head position. Returns the observation dict."""
        self.pos = tuple(int(v) for v in pos)
        self.heading = heading
        self.stopped = stopped
        if last_action is not None:
            self.history.append(last_action)
        R = patch.shape[1] // 2
        at_home = patch[OWN_LAND, R, R] > 0.5
        if at_home:
            if self.trail:
                self._write_patch(patch)
                self._capture()
            self.exit_pos = self.pos
            self.steps_out = 0
        else:
            if not self.trail or self.trail[-1] != self.pos:
                self.trail.append(self.pos)
            self.steps_out += 1
        self._write_patch(patch)
        if at_home:
            self.map[self._idx(self.pos)] = M_OWN
        self.tick += 1
        visible = [(self.pos[0] + y - R, self.pos[1] + x - R, self.tick)
                   for y, x in zip(*np.nonzero(patch[ENEMY_HEAD] > 0.5))]
        # an enemy seen k ticks ago may now be k tiles closer: remember it for a
        # while (except where we can see it is gone)
        keep = []
        for (y, x, t) in self.seen_enemies:
            if self.tick - t > self.cfg.enemy_memory:
                continue
            if abs(y - self.pos[0]) <= R and abs(x - self.pos[1]) <= R:
                continue   # inside the view: it would be in `visible` if still there
            keep.append((y, x, t))
        self.seen_enemies = visible + keep
        enemy_heads = [(y, x, self.tick - t) for (y, x, t) in self.seen_enemies]
        enemy_trail = np.argwhere(patch[ENEMY_TRAIL] > 0.5) - R + np.array(self.pos)
        mask, info = self.shield(at_home, enemy_heads, enemy_trail)
        self.info = info
        return {"grid": self._grid(patch), "vec": self._vec(at_home, info, mask),
                "mask": mask}

    # ------------------------------------------------------------------
    def shield(self, at_home: bool, enemy_heads, enemy_trail) -> tuple[np.ndarray, dict]:
        cfg = self.cfg
        M = cfg.shield_radius
        cy, cx = self._idx(self.pos)
        sub = self.map[cy - M:cy + M + 1, cx - M:cx + M + 1]
        free = (sub != M_WALL) & (sub != M_TRAIL)
        home = sub == M_OWN
        D = geodesic(free, home, 2 * M)
        # open regions: a move into a region that reaches the window border (or
        # home) cannot be a trap, even when home itself is out of the window
        labels, _ = ndimage.label(free, structure=_FOUR)
        open_ids = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0],
                                                 labels[:, -1]])).tolist())
        open_ids |= set(np.unique(labels[home]).tolist())
        open_ids.discard(0)
        moves = []
        for a in (A_LEFT, A_STRAIGHT, A_RIGHT):
            d = turn(self.heading, a)
            ny, nx = M + DY[d], M + DX[d]
            fatal = not free[ny, nx]
            dist = 0 if home[ny, nx] else int(D[ny, nx])
            escapable = dist < BIG or int(labels[ny, nx]) in open_ids
            moves.append((a, ny, nx, fatal, dist, escapable))
        safe = [m for m in moves if not m[3]]
        if any(m[5] for m in safe):
            safe = [m for m in safe if m[5]]   # never walk into a closed pocket
        # avoid head-on collisions: do not step where a visible enemy head can
        # also step this tick (or onto it), unless nothing else is left
        near = [(y - self.pos[0] + M, x - self.pos[1] + M)
                for (y, x, age) in enemy_heads if age == 0]
        if near:
            far = [m for m in safe
                   if all(abs(m[1] - hy) + abs(m[2] - hx) > 1 for hy, hx in near)]
            if far:
                safe = far
        d_home = min((m[4] + 1 for m in safe), default=BIG)
        if at_home and not self.trail:
            d_home = 0
        # threat: a visible enemy head close to our trail
        d_enemy = BIG
        if self.trail and enemy_heads:
            t = np.array(self.trail)
            for (ey, ex, age) in enemy_heads:
                d = int(np.min(np.abs(t[:, 0] - ey) + np.abs(t[:, 1] - ex))) - age
                d_enemy = min(d_enemy, max(d, 1))
        threatened = bool(self.trail) and d_enemy <= d_home + cfg.threat_margin
        mask = np.zeros(N_ACTIONS, bool)
        mode = "free"
        if cfg.shield and threatened:
            if d_home < d_enemy:
                mode = "close"
                for a, ny, nx, fatal, dist, _ in safe:
                    mask[a] = dist + 1 == d_home
            else:
                targets = np.zeros_like(free)
                for (y, x) in enemy_trail:
                    iy, ix = int(y) - self.pos[0] + M, int(x) - self.pos[1] + M
                    if 0 <= iy < targets.shape[0] and 0 <= ix < targets.shape[1]:
                        targets[iy, ix] = True
                if targets.any():
                    K = geodesic(free | targets, targets, 2 * M)
                    kd = [(0 if targets[ny, nx] else int(K[ny, nx]), a)
                          for a, ny, nx, fatal, _, _ in safe]
                    best = min((k for k, _ in kd), default=BIG)
                    if best < BIG:
                        mode = "attack"
                        for k, a in kd:
                            mask[a] = k == best
                if mode != "attack" and d_home < BIG:
                    mode = "flee"
                    for a, ny, nx, fatal, dist, _ in safe:
                        mask[a] = dist + 1 == d_home
        if not mask.any():
            if cfg.shield:
                # no tail biting and no self-trapping (safe is already filtered)
                for a, *_ in safe:
                    mask[a] = True
                mask[A_IDLE] = (at_home and not self.trail) or not safe
            else:
                mask[:] = True
        info = {"mode": mode, "d_home": d_home, "d_enemy": d_enemy, "threatened": threatened}
        return mask, info

    # ------------------------------------------------------------------
    def _grid(self, patch: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        h = self.heading
        local = np.rot90(patch, k=h, axes=(1, 2))
        Mr = cfg.memory_radius
        cy, cx = self._idx(self.pos)
        sub = self.map[cy - Mr:cy + Mr + 1, cx - Mr:cx + Mr + 1]
        S, p = 2 * cfg.view_radius + 1, cfg.pool
        mem = np.stack([sub == M_OWN, sub == M_TRAIL, sub == M_WALL]).astype(np.float32)
        mem = mem.reshape(N_MEMORY_CHANNELS, S, p, S, p).max(axis=(2, 4))
        mem = np.rot90(mem, k=h, axes=(1, 2))
        return np.ascontiguousarray(np.concatenate([local, mem]), dtype=np.float32)

    def _vec(self, at_home: bool, info: dict, mask: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        hist = np.zeros((cfg.history, N_ACTIONS), np.float32)
        for i, a in enumerate(list(self.history)[::-1]):   # most recent first
            hist[i, a] = 1.0
        M = cfg.shield_radius
        ey, ex = rotate_vec(self.exit_pos[0] - self.pos[0], self.exit_pos[1] - self.pos[1],
                            self.heading)
        s = np.zeros(N_VEC_SCALARS, np.float32)
        s[0] = float(at_home)
        s[1] = min(len(self.trail) / 50.0, 1.0)
        s[2] = min(self.steps_out / 100.0, 1.0)
        s[3] = min(info["d_home"] / (2.0 * M), 1.0)
        s[4] = np.clip(ey / M, -1, 1)
        s[5] = np.clip(ex / M, -1, 1)
        s[6] = float(info["threatened"])
        s[7] = float(info["mode"] == "close")
        s[8] = float(info["mode"] == "attack")
        s[9] = 1.0 if info["d_enemy"] >= BIG else min(info["d_enemy"] / (2.0 * M), 1.0)
        s[10] = float(self.stopped)
        s[11] = float(info["mode"] == "flee")
        return np.concatenate([hist.ravel(), s, mask.astype(np.float32)])


def obs_dims(cfg: AgentStateConfig) -> tuple[tuple[int, int, int], int]:
    S = 2 * cfg.view_radius + 1
    return (N_CHANNELS + N_MEMORY_CHANNELS, S, S), cfg.history * N_ACTIONS + N_VEC_SCALARS + N_ACTIONS
