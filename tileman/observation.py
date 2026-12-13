"""The local view shared by the simulator and the browser bridge.

Both sides build a *screen-aligned* multi-hot patch of shape
``(N_CHANNELS, 2R+1, 2R+1)`` centred on the agent's head (north = up). The
simulator builds it from the game state, the browser from a screenshot.
:mod:`tileman.agent_state` then adds memory, the safety shield and rotation.
"""
from __future__ import annotations

import numpy as np

WALL, OWN_LAND, OWN_TRAIL, ENEMY_LAND, ENEMY_TRAIL, ENEMY_HEAD = range(6)
CHANNEL_NAMES = ["wall", "own_land", "own_trail", "enemy_land", "enemy_trail", "enemy_head"]
N_CHANNELS = len(CHANNEL_NAMES)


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
