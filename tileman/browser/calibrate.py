"""Help configure the screen parser for a new game.

Opens the page, optionally runs the start actions of an existing config, then
saves a screenshot of the canvas, the most frequent colours (quantised), the
colour under the canvas centre (should be your head), and an estimate of the
tile size from the spacing of colour edges around the centre.
"""
from __future__ import annotations

import io
import json
import os

import numpy as np


def dominant_colors(img: np.ndarray, k: int = 16, q: int = 8):
    flat = (img[..., :3].reshape(-1, 3) // q) * q + q // 2
    vals, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-counts)[:k]
    total = counts.sum()
    return [{"rgb": vals[i].tolist(), "share": round(float(counts[i] / total), 4)} for i in order]


def estimate_cell_px(img: np.ndarray, max_cell: int = 80) -> float | None:
    """Guess the tile size: colour edges sit on the tile grid, so their positions
    modulo the tile size pile up on one phase (chance-corrected)."""
    h, w = img.shape[:2]
    a = img[..., :3].astype(int)
    xs = [np.nonzero(np.abs(np.diff(a[y], axis=0)).sum(1) > 30)[0] + 1
          for y in range(0, h, 7)]
    ys = [np.nonzero(np.abs(np.diff(a[:, x], axis=0)).sum(1) > 30)[0] + 1
          for x in range(0, w, 7)]
    if not any(len(e) for e in xs + ys):
        return None
    ex = np.concatenate(xs)
    ey = np.concatenate(ys)
    best, best_score = None, -1.0
    for v in range(6, max_cell + 1):
        good = 0
        for edges in (ex, ey):     # one grid offset per axis (the camera is global)
            if len(edges):
                m = np.bincount(edges % v, minlength=v).astype(float)
                good += (m + np.roll(m, 1) + np.roll(m, -1)).max()
        # share of edges on one grid phase (+-1 px), minus what chance gives
        score = good / (len(ex) + len(ey)) - 3.0 / v
        if score > best_score:
            best, best_score = v, score
    return float(best)


def calibrate(args) -> dict:
    from PIL import Image
    from playwright.sync_api import sync_playwright

    from .agent import launch_browser, run_actions
    from .screen import BrowserConfig

    cfg = BrowserConfig.load(args.browser_config) if args.browser_config else BrowserConfig()
    os.makedirs(args.out, exist_ok=True)
    with sync_playwright() as pw:
        browser = launch_browser(pw, args.headless)
        page = browser.new_page(viewport={"width": cfg.viewport[0], "height": cfg.viewport[1]},
                                device_scale_factor=1)
        page.goto(args.url, wait_until="domcontentloaded")
        if args.browser_config:
            run_actions(page, cfg.start_actions)
        page.wait_for_timeout(int(args.wait * 1000))
        page.screenshot(path=os.path.join(args.out, "page.png"))
        loc = page.locator(cfg.canvas_selector).first
        try:
            png = loc.screenshot()
        except Exception:
            png = page.screenshot()
        browser.close()
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    Image.fromarray(img).save(os.path.join(args.out, "canvas.png"))
    h, w = img.shape[:2]
    c = img[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3].reshape(-1, 3).mean(0)
    report = {
        "canvas_size": [w, h],
        "center_rgb": [int(v) for v in c],
        "estimated_cell_px": estimate_cell_px(img),
        "dominant_colors": dominant_colors(img),
        "hint": "Put background/wall colours in 'colors', set cell_px, and check "
                "the parse with `tileman browser --debug-dir`.",
    }
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return report
