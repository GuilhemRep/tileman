"""Egocentric observation shared by the simulator and the browser bridge.

Both sides first build a *screen-aligned* multi-hot patch of shape
``(N_CHANNELS, 2R+1, 2R+1)`` centred on the agent's head (north = up), then call
:func:`finalize` which rotates it so the agent always faces up and derives a few
scalar features from the patch only. Because the scalars only use what is
visible in the patch, the same policy runs unchanged on screenshots.
"""
from __future__ import annotations

import numpy as np

WALL, OWN_LAND, OWN_TRAIL, ENEMY_LAND, ENEMY_TRAIL, ENEMY_HEAD = range(6)
CHANNEL_NAMES = ["wall", "own_land", "own_trail", "enemy_land", "enemy_trail", "enemy_head"]
N_CHANNELS = len(CHANNEL_NAMES)
N_SCALARS = 7


def patch_from_game(game, pid: int, radius: int) -> np.ndarray:
    """Screen-aligned patch around player ``pid`` from the simulator state."""
    S = 2 * radius + 1
    patch = np.zeros((N_CHANNELS, S, S), dtype=np.float32)
    patch[WALL] = 1.0
    p = game.players[pid]
    cy, cx = p.pos
    y0, x0 = cy - radius, cx - radius
    gy0, gx0 = max(y0, 0), max(x0, 0)
    gy1, gx1 = min(y0 + S, game.H), min(x0 + S, game.W)
    if gy1 <= gy0 or gx1 <= gx0:
        return patch
    py0, px0 = gy0 - y0, gx0 - x0
    sl_p = (slice(py0, py0 + gy1 - gy0), slice(px0, px0 + gx1 - gx0))
    owner = game.owner[gy0:gy1, gx0:gx1]
    trail = game.trail[gy0:gy1, gx0:gx1]
    code = pid + 1
    patch[WALL][sl_p] = 0.0
    patch[OWN_LAND][sl_p] = owner == code
    patch[OWN_TRAIL][sl_p] = trail == code
    patch[ENEMY_LAND][sl_p] = (owner != 0) & (owner != code)
    patch[ENEMY_TRAIL][sl_p] = (trail != 0) & (trail != code)
    for o in game.players:
        if o.alive and o.pid != pid:
            hy, hx = o.pos[0] - y0, o.pos[1] - x0
            if 0 <= hy < S and 0 <= hx < S:
                patch[ENEMY_HEAD, hy, hx] = 1.0
    return patch


def finalize(patch: np.ndarray, heading: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a screen-aligned patch so ``heading`` points up; compute scalars.

    heading: 0=up, 1=right, 2=down, 3=left (screen / world frame).
    """
    grid = np.ascontiguousarray(np.rot90(patch, k=heading, axes=(1, 2)), dtype=np.float32)
    S = grid.shape[1]
    R = S // 2
    scalars = np.zeros(N_SCALARS, dtype=np.float32)
    scalars[0] = grid[OWN_LAND, R, R]
    scalars[1] = min(grid[OWN_TRAIL].sum() / (2.0 * S), 1.0)
    ys, xs = np.nonzero(grid[OWN_LAND] > 0.5)
    if len(ys):
        d = np.abs(ys - R) + np.abs(xs - R)
        i = int(np.argmin(d))
        scalars[2] = (ys[i] - R) / R
        scalars[3] = (xs[i] - R) / R
        scalars[4] = 1.0
    ys, xs = np.nonzero(grid[ENEMY_HEAD] > 0.5)
    if len(ys):
        d = np.abs(ys - R) + np.abs(xs - R)
        scalars[5] = 1.0 - min(d.min() / (2.0 * R), 1.0)
        scalars[6] = 1.0
    return grid, scalars


def observe(game, pid: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
    p = game.players[pid]
    return finalize(patch_from_game(game, pid, radius), p.direction)
