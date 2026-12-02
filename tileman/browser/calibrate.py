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
    """Distances between colour changes along the centre row/column; the most
    common short run length is a guess for the tile size."""
    h, w = img.shape[:2]
    runs = []
    for line in (img[h // 2, :, :3].astype(int), img[:, w // 2, :3].astype(int)):
        change = np.nonzero(np.abs(np.diff(line, axis=0)).sum(1) > 30)[0]
        d = np.diff(change)
        runs += [int(x) for x in d if 4 <= x <= max_cell]
    if not runs:
        return None
    vals, counts = np.unique(runs, return_counts=True)
    return float(vals[np.argmax(counts)])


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
