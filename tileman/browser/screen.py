"""Turn browser screenshots into the same egocentric patch the simulator produces.

Assumptions (true for tileman.io / paper.io-like games, adjust in the JSON):
  * the camera follows the player, so its head sits at a fixed pixel position
    (canvas centre + ``center_offset``);
  * the map is a square grid whose tiles are ``cell_px`` screenshot pixels wide;
  * every tile class can be recognised by its colour (``colors``), and colours
    that match nothing are treated as ``unknown_as`` (enemy land by default).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from ..observation import (ENEMY_HEAD, ENEMY_LAND, ENEMY_TRAIL, N_CHANNELS, OWN_LAND,
                           OWN_TRAIL, WALL)

CLASS_TO_CHANNEL = {
    "wall": WALL, "own_land": OWN_LAND, "own_trail": OWN_TRAIL, "own_head": None,
    "enemy_land": ENEMY_LAND, "enemy_trail": ENEMY_TRAIL, "enemy_head": ENEMY_HEAD,
    "background": None,
}
DIR_KEYS = ["up", "right", "down", "left"]
DY = [-1, 0, 1, 0]
DX = [0, 1, 0, -1]


@dataclass
class BrowserConfig:
    url: str = "http://127.0.0.1:8765/"
    canvas_selector: str = "canvas"
    viewport: tuple[int, int] = (1280, 800)
    capture: str = "screenshot"           # "screenshot" (any game) | "canvas_js" (2D canvas)
    cell_px: float = 20.0
    center_offset: tuple[float, float] = (0.0, 0.0)   # (x, y) px from canvas centre
    sample_px: int = 2                    # half-size of the averaged pixel square
    colors: dict[str, list[list[int]]] = field(default_factory=dict)
    color_tolerance: float = 40.0
    unknown_as: str = "enemy_land"
    auto_own_colors: bool = False         # learn own land / trail colours in-game
    keys: dict[str, str] = field(default_factory=lambda: {
        "up": "ArrowUp", "right": "ArrowRight", "down": "ArrowDown", "left": "ArrowLeft",
        "idle": "e"})
    tick_ms: float = 150.0                # decision period, ~ game move period
    sync: str = "change"                  # "change": decide when the view changes
                                          # (i.e. on each game tick); "timer": every tick_ms
    poll_ms: float = 15.0                 # capture period while waiting for a change
    initial_heading: int | None = None    # None = press a key to set it at start
    start_actions: list[dict] = field(default_factory=list)
    restart_actions: list[dict] = field(default_factory=list)
    death_selector: str | None = None     # element visible when we are dead
    death_by_missing_head: int = 0        # >0: N frames without own head = dead
    score_selector: str | None = None     # element whose text is the score
    view_radius: int | None = None        # tiles sampled around the head (>= the model's)

    @classmethod
    def load(cls, path: str) -> "BrowserConfig":
        with open(path) as f:
            d = json.load(f)
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        cfg = cls(**d)
        cfg.viewport = tuple(cfg.viewport)
        cfg.center_offset = tuple(cfg.center_offset)
        return cfg


class ScreenParser:
    def __init__(self, cfg: BrowserConfig, radius: int):
        self.cfg = cfg
        self.R = radius
        self._build_palette()

    def _build_palette(self):
        names, cols = [], []
        for cls_name, lst in self.cfg.colors.items():
            if cls_name not in CLASS_TO_CHANNEL:
                raise ValueError(f"unknown color class {cls_name!r}; "
                                 f"use one of {list(CLASS_TO_CHANNEL)}")
            for c in lst:
                names.append(cls_name)
                cols.append(c[:3])
        self.class_names = names
        self.palette = np.array(cols, dtype=np.float32).reshape(-1, 3)

    def learn_color(self, cls_name: str, rgb) -> None:
        rgb = [int(v) for v in rgb[:3]]
        lst = self.cfg.colors.setdefault(cls_name, [])
        if rgb not in lst:
            lst.append(rgb)
            self._build_palette()

    # -- sampling -------------------------------------------------------
    def sample_points(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Pixel (x, y) centres of the (2R+1)^2 tiles around the head."""
        cx = width / 2.0 + self.cfg.center_offset[0]
        cy = height / 2.0 + self.cfg.center_offset[1]
        k = np.arange(-self.R, self.R + 1)
        xs = cx + k * self.cfg.cell_px
        ys = cy + k * self.cfg.cell_px
        return xs, ys

    def sample_image(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """img: HxWx3 uint8. Returns (S,S,3) mean colours and (S,S) in-image mask."""
        h, w = img.shape[:2]
        xs, ys = self.sample_points(w, h)
        S = 2 * self.R + 1
        out = np.zeros((S, S, 3), np.float32)
        inside = np.zeros((S, S), bool)
        r = self.cfg.sample_px
        for i, y in enumerate(ys):
            yi = int(round(y))
            if yi - r < 0 or yi + r >= h:
                continue
            for j, x in enumerate(xs):
                xi = int(round(x))
                if xi - r < 0 or xi + r >= w:
                    continue
                out[i, j] = img[yi - r:yi + r + 1, xi - r:xi + r + 1, :3].reshape(-1, 3).mean(0)
                inside[i, j] = True
        return out, inside

    # -- classification -------------------------------------------------
    def classify(self, colors: np.ndarray, inside: np.ndarray) -> np.ndarray:
        """(S,S,3) colours -> (S,S) array of class names (object dtype)."""
        S = colors.shape[0]
        flat = colors.reshape(-1, 3)
        labels = np.full(flat.shape[0], self.cfg.unknown_as, dtype=object)
        if len(self.palette):
            d = np.linalg.norm(flat[:, None, :] - self.palette[None, :, :], axis=2)
            best = d.argmin(1)
            ok = d[np.arange(len(flat)), best] <= self.cfg.color_tolerance
            for idx in np.nonzero(ok)[0]:
                labels[idx] = self.class_names[best[idx]]
        labels = labels.reshape(S, S)
        labels[~inside] = "wall"
        return labels

    def to_patch(self, labels: np.ndarray, heading: int | None = None) -> np.ndarray:
        S = labels.shape[0]
        patch = np.zeros((N_CHANNELS, S, S), np.float32)
        for name, ch in CLASS_TO_CHANNEL.items():
            if ch is not None:
                patch[ch][labels == name] = 1.0
        # The head is drawn over its tile. In the simulator that tile is our land
        # (at home) or our trail (outside). Decide from the tile behind us.
        R = S // 2
        if labels[R, R] == "own_head":
            if heading is not None:
                by, bx = R - DY[heading], R - DX[heading]
                behind = labels[by, bx]
            else:
                behind = None
            if behind == "own_trail":
                patch[OWN_TRAIL, R, R] = 1.0
            elif behind == "own_land" or (labels[R - 1:R + 2, R - 1:R + 2] == "own_land").sum() >= 4:
                patch[OWN_LAND, R, R] = 1.0
            else:
                patch[OWN_TRAIL, R, R] = 1.0
        return patch

    def parse(self, img: np.ndarray, heading: int | None = None):
        colors, inside = self.sample_image(img)
        labels = self.classify(colors, inside)
        return self.to_patch(labels, heading), labels, colors


def labels_to_ascii(labels: np.ndarray) -> str:
    sym = {"background": ".", "wall": "X", "own_land": "#", "own_trail": "+",
           "own_head": "@", "enemy_land": "e", "enemy_trail": "t", "enemy_head": "E"}
    return "\n".join("".join(sym.get(c, "?") for c in row) for row in labels)


def estimate_motion(prev: np.ndarray, cur: np.ndarray, min_margin: float = 0.03,
                    min_informative: int = 6) -> int | None:
    """Direction the player moved between two label grids of a camera that
    follows the head (0=up,1=right,2=down,3=left), or None if unclear.

    If the player moved by (dy, dx), then ``cur[i, j] == prev[i+dy, j+dx]``.
    The head's 3x3 neighbourhood (trail growth) and enemy heads are ignored.
    """
    S = prev.shape[0]
    R = S // 2
    ignore = np.zeros((S, S), bool)
    ignore[R - 1:R + 2, R - 1:R + 2] = True
    ignore |= (cur == "enemy_head") | (cur == "own_head")
    scores = []
    for d in range(4):
        dy, dx = DY[d], DX[d]
        ys = slice(max(0, -dy), S - max(0, dy))
        xs = slice(max(0, -dx), S - max(0, dx))
        ps = slice(max(0, dy), S - max(0, -dy))
        px = slice(max(0, dx), S - max(0, -dx))
        c, p, ig = cur[ys, xs], prev[ps, px], ignore[ys, xs] | (prev[ps, px] == "enemy_head")
        scores.append(float(np.mean((c == p)[~ig])))
    # informative only if the shifted views differ from the unshifted one
    differs = int(np.sum((cur != prev) & ~ignore))
    if differs < min_informative:
        return None
    order = np.argsort(scores)[::-1]
    if scores[order[0]] - scores[order[1]] < min_margin:
        return None
    return int(order[0])
