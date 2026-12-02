"""Rendering helpers: ANSI text and RGB images / GIFs."""
from __future__ import annotations

import numpy as np

PALETTE = np.array([
    (66, 135, 245),   # player 0 (agent): blue
    (235, 64, 52),    # red
    (52, 199, 89),    # green
    (245, 166, 35),   # orange
    (175, 82, 222),   # purple
    (0, 199, 190),    # teal
    (255, 214, 10),   # yellow
    (255, 55, 95),    # pink
], dtype=np.float32)
BACKGROUND = np.array((240, 240, 240), dtype=np.float32)


def player_color(pid: int) -> np.ndarray:
    return PALETTE[pid % len(PALETTE)]


def render_rgb(game, cell: int = 8) -> np.ndarray:
    H, W = game.H, game.W
    img = np.tile(BACKGROUND, (H, W, 1))
    for p in game.players:
        c = player_color(p.pid)
        img[game.owner == p.code] = c * 0.75 + BACKGROUND * 0.25
        img[game.trail == p.code] = c * 0.4 + BACKGROUND * 0.6
    for p in game.players:
        if p.alive:
            img[p.pos] = player_color(p.pid) * 0.6
    img = np.repeat(np.repeat(img, cell, axis=0), cell, axis=1)
    return img.clip(0, 255).astype(np.uint8)


def render_ansi(game) -> str:
    chars = []
    heads = {p.pos: p.pid for p in game.players if p.alive}
    for y in range(game.H):
        row = []
        for x in range(game.W):
            if (y, x) in heads:
                row.append("@" if heads[(y, x)] == 0 else chr(ord("A") + heads[(y, x)] - 1))
            elif game.trail[y, x]:
                t = game.trail[y, x] - 1
                row.append("+" if t == 0 else chr(ord("a") + t - 1))
            elif game.owner[y, x]:
                o = game.owner[y, x] - 1
                row.append("#" if o == 0 else str(o % 10))
            else:
                row.append(".")
        chars.append("".join(row))
    return "\n".join(chars)


def save_gif(frames: list[np.ndarray], path: str, fps: int = 15) -> None:
    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)
