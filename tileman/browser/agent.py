"""Play the real (browser) game with a trained policy using Playwright.

Loop: capture the canvas -> sample the tiles around the head -> build the same
egocentric observation as in training -> policy -> arrow key.
"""
from __future__ import annotations

import io
import json
import os
import time

import numpy as np

from ..game import turn
from ..observation import finalize
from .screen import (DIR_KEYS, DX, DY, BrowserConfig, ScreenParser, estimate_motion,
                     labels_to_ascii)

CHROMIUM_FALLBACK = "/opt/pw-browsers/chromium"

# JS that samples averaged colours at given canvas pixel positions (2D canvas only)
_JS_SAMPLE = """
([sel, pts, r]) => {
  const c = document.querySelector(sel);
  const ctx = c.getContext('2d', {willReadFrequently: true});
  const sx = c.width / c.clientWidth, sy = c.height / c.clientHeight;
  const out = [];
  for (const [x, y] of pts) {
    const px = Math.round(x * sx), py = Math.round(y * sy);
    if (px - r < 0 || py - r < 0 || px + r >= c.width || py + r >= c.height) { out.push(null); continue; }
    const d = ctx.getImageData(px - r, py - r, 2 * r + 1, 2 * r + 1).data;
    let R = 0, G = 0, B = 0; const n = d.length / 4;
    for (let i = 0; i < d.length; i += 4) { R += d[i]; G += d[i + 1]; B += d[i + 2]; }
    out.push([R / n, G / n, B / n]);
  }
  return out;
}
"""


def launch_browser(pw, headless: bool):
    path = os.environ.get("TILEMAN_CHROMIUM")
    try:
        if path:
            return pw.chromium.launch(headless=headless, executable_path=path)
        return pw.chromium.launch(headless=headless)
    except Exception:
        if os.path.exists(CHROMIUM_FALLBACK):
            return pw.chromium.launch(headless=headless, executable_path=CHROMIUM_FALLBACK,
                                      args=["--no-sandbox"])
        raise


def run_actions(page, actions: list[dict]) -> None:
    """Small DSL: {"click": sel} {"fill": [sel, text]} {"press": key} {"wait": ms}
    {"wait_for": sel} {"click_xy": [x, y]}."""
    for a in actions:
        if "click" in a:
            page.click(a["click"], timeout=a.get("timeout", 10000))
        elif "fill" in a:
            page.fill(a["fill"][0], a["fill"][1])
        elif "press" in a:
            page.keyboard.press(a["press"])
        elif "wait" in a:
            page.wait_for_timeout(a["wait"])
        elif "wait_for" in a:
            page.wait_for_selector(a["wait_for"], state="visible", timeout=a.get("timeout", 15000))
        elif "click_xy" in a:
            page.mouse.click(*a["click_xy"])
        else:
            raise ValueError(f"unknown action {a}")


class BrowserPlayer:
    def __init__(self, page, cfg: BrowserConfig, model, deterministic=True, debug_dir=None):
        self.page = page
        self.cfg = cfg
        self.model = model
        self.deterministic = deterministic
        self.R = cfg.view_radius or model.view_radius
        self.parser = ScreenParser(cfg, self.R)
        self.canvas = page.locator(cfg.canvas_selector).first
        self.debug_dir = debug_dir
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)

    # -- capture ----------------------------------------------------------
    def capture(self):
        """Returns (labels, colors, inside, img-or-None)."""
        if self.cfg.capture == "canvas_js":
            box = self.canvas.bounding_box()
            xs, ys = self.parser.sample_points(box["width"], box["height"])
            pts = [[float(x), float(y)] for y in ys for x in xs]
            vals = self.page.evaluate(_JS_SAMPLE, [self.cfg.canvas_selector, pts, self.cfg.sample_px])
            S = 2 * self.R + 1
            colors = np.zeros((S * S, 3), np.float32)
            inside = np.zeros(S * S, bool)
            for i, v in enumerate(vals):
                if v is not None:
                    colors[i] = v
                    inside[i] = True
            colors, inside = colors.reshape(S, S, 3), inside.reshape(S, S)
            labels = self.parser.classify(colors, inside)
            img = None
        else:
            from PIL import Image
            png = self.canvas.screenshot(animations="allow")
            img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
            colors, inside = self.parser.sample_image(img)
            labels = self.parser.classify(colors, inside)
        return labels, colors, inside, img

    def _auto_learn(self, labels, colors, heading, was_home):
        """Learn own colours at spawn (centre = head, ring = land) and the trail
        colour the first time we step out of our land."""
        R = self.R
        c = self.cfg.colors
        if "own_head" not in c or not c["own_head"]:
            self.parser.learn_color("own_head", colors[R, R])
            ring = [colors[R + dy, R + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
            self.parser.learn_color("own_land", np.median(np.array(ring), axis=0))
            return True
        if ("own_trail" not in c or not c["own_trail"]) and was_home and heading is not None:
            by, bx = R - DY[heading], R - DX[heading]
            if labels[by, bx] not in ("own_land", "own_head", "wall") and labels[R, R] == "own_head":
                bb = R - 2 * DY[heading], R - 2 * DX[heading]
                if labels[bb] == "own_land":
                    self.parser.learn_color("own_trail", colors[by, bx])
                    return True
        return False

    def is_dead(self, labels, missing_head_frames) -> bool:
        if self.cfg.death_selector:
            try:
                if self.page.locator(self.cfg.death_selector).first.is_visible():
                    return True
            except Exception:
                pass
        if self.cfg.death_by_missing_head and missing_head_frames >= self.cfg.death_by_missing_head:
            return True
        return False

    def read_score(self):
        if not self.cfg.score_selector:
            return None
        try:
            return self.page.locator(self.cfg.score_selector).first.inner_text(timeout=500)
        except Exception:
            return None

    # -- one game ---------------------------------------------------------
    def play_game(self, max_seconds: float) -> dict:
        # The heading is tracked from what we press *and* corrected from the
        # observed motion of the view (a key can be ignored, e.g. a reversal).
        heading = self.cfg.initial_heading if self.cfg.initial_heading is not None else 0
        corrections = 0
        t0 = time.time()
        steps = 0
        missing = 0
        max_land = 0.0
        last_score = None
        was_home = True
        latencies = []
        prev_labels = None
        while time.time() - t0 < max_seconds:
            tick = time.time()
            labels, colors, inside, img = self.capture()
            if self.cfg.sync == "change" and prev_labels is not None:
                # wait for the game to advance one tile (the view shifts)
                deadline = tick + 2.0 * self.cfg.tick_ms / 1000.0
                while np.array_equal(labels, prev_labels) and time.time() < deadline:
                    time.sleep(self.cfg.poll_ms / 1000.0)
                    labels, colors, inside, img = self.capture()
                tick = time.time()
            if prev_labels is not None:
                moved = estimate_motion(prev_labels, labels)
                if moved is not None and moved != heading:
                    heading = moved
                    corrections += 1
            prev_labels = labels
            if self.cfg.auto_own_colors and self._auto_learn(labels, colors, heading, was_home):
                labels = self.parser.classify(colors, inside)
            patch = self.parser.to_patch(labels, heading)
            missing = 0 if labels[self.R, self.R] == "own_head" or patch[1, self.R, self.R] else missing + 1
            if self.is_dead(labels, missing):
                break
            was_home = bool(patch[1, self.R, self.R])
            max_land = max(max_land, float(patch[1].mean()))
            grid, scalars = finalize(patch, heading)
            action = self.model.act(grid, scalars, self.deterministic)
            new_heading = turn(heading, action)
            if new_heading != heading:
                self.page.keyboard.press(self.cfg.keys[DIR_KEYS[new_heading]])
                heading = new_heading
            steps += 1
            s = self.read_score() if steps % 10 == 0 else None
            if s is not None:
                last_score = s
            if self.debug_dir and steps % 5 == 0:
                with open(os.path.join(self.debug_dir, f"step_{steps:05d}.txt"), "w") as f:
                    f.write(f"heading={DIR_KEYS[heading]} action={action}\n")
                    f.write(labels_to_ascii(labels))
                if img is not None and steps % 25 == 0:
                    from PIL import Image
                    Image.fromarray(img).save(os.path.join(self.debug_dir, f"step_{steps:05d}.png"))
            elapsed = time.time() - tick
            latencies.append(elapsed)
            if self.cfg.sync != "change":
                time.sleep(max(0.0, self.cfg.tick_ms / 1000.0 - elapsed))
        return {"seconds": round(time.time() - t0, 2), "decisions": steps,
                "died": time.time() - t0 < max_seconds,
                "max_visible_land_frac": round(max_land, 4),
                "score_text": last_score or self.read_score(),
                "mean_decision_ms": round(1000 * float(np.mean(latencies or [0])), 1),
                "heading_corrections": corrections}


def run_browser_agent(args) -> list[dict]:
    from playwright.sync_api import sync_playwright

    from ..rl.model import load_checkpoint

    cfg = BrowserConfig.load(args.browser_config)
    if args.url:
        cfg.url = args.url
    model, _ = load_checkpoint(args.model)
    results = []
    with sync_playwright() as pw:
        browser = launch_browser(pw, args.headless)
        ctx = browser.new_context(viewport={"width": cfg.viewport[0], "height": cfg.viewport[1]},
                                  device_scale_factor=1)
        page = ctx.new_page()
        page.goto(cfg.url, wait_until="domcontentloaded")
        run_actions(page, cfg.start_actions)
        player = BrowserPlayer(page, cfg, model, not args.stochastic, args.debug_dir)
        for g in range(args.games):
            res = player.play_game(args.max_seconds)
            res["game"] = g
            results.append(res)
            print(json.dumps(res), flush=True)
            with open(args.log, "a") as f:
                f.write(json.dumps(res) + "\n")
            if g + 1 < args.games:
                run_actions(page, cfg.restart_actions or cfg.start_actions)
        browser.close()
    return results
