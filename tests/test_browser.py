"""End-to-end check of the screen parser against the local mock game page."""
import os

import numpy as np
import pytest

from tileman.browser.screen import BrowserConfig, ScreenParser
from tileman.observation import ENEMY_HEAD, ENEMY_LAND, ENEMY_TRAIL, patch_from_game

CFG = os.path.join(os.path.dirname(__file__), "..", "configs", "browser_mock.json")


def test_parser_on_synthetic_image():
    cfg = BrowserConfig.load(CFG)
    parser = ScreenParser(cfg, radius=3)
    bg = cfg.colors["background"][0]
    land = cfg.colors["own_land"][0]
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = bg
    img[100:140, 80:140] = land            # tiles right/below the centre
    img[90:110, 90:110] = cfg.colors["own_head"][0]
    patch, labels, _ = parser.parse(img, heading=0)
    assert labels[3, 3] == "own_head"
    assert labels[4, 4] == "own_land" and labels[0, 0] == "background"


@pytest.mark.slow
def test_mock_page_matches_simulator():
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright

    from tileman.browser.agent import launch_browser
    from tileman.browser.mock.server import serve

    httpd, mock = serve("127.0.0.1", 8799, n_bots=4, tick_ms=150, seed=1, block=False)
    try:
        cfg = BrowserConfig.load(CFG)
        R = 8
        parser = ScreenParser(cfg, R)
        with sync_playwright() as pw:
            browser = launch_browser(pw, headless=True)
            page = browser.new_page(viewport={"width": 900, "height": 800}, device_scale_factor=1)
            page.goto("http://127.0.0.1:8799/")
            page.wait_for_timeout(800)   # game is in the menu: frozen state
            page.evaluate("document.getElementById('menu').style.display='none'")
            from PIL import Image
            import io
            png = page.locator("#game").screenshot()
            browser.close()
        img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
        heading = mock.game.players[0].direction
        patch, labels, _ = parser.parse(img, heading)
        truth = patch_from_game(mock.game, 0, R)
        # enemy heads are drawn on top of land/trail in the page
        mask = truth[ENEMY_HEAD] == 0
        for ch in range(truth.shape[0]):
            if ch in (ENEMY_HEAD, ENEMY_LAND, ENEMY_TRAIL):
                continue
            assert np.array_equal(patch[ch][mask], truth[ch][mask]), ch
        assert np.array_equal(patch[ENEMY_HEAD], truth[ENEMY_HEAD])
    finally:
        httpd.shutdown()


def test_estimate_motion():
    from tileman.browser.screen import estimate_motion
    rng = np.random.default_rng(0)
    world = rng.choice(np.array(["background", "enemy_land", "own_land"], dtype=object), (40, 40))
    R, y, x = 6, 20, 20
    view = lambda y, x: world[y - R:y + R + 1, x - R:x + R + 1]
    for d, (dy, dx) in enumerate([(-1, 0), (0, 1), (1, 0), (0, -1)]):
        assert estimate_motion(view(y, x), view(y + dy, x + dx)) == d
    flat = np.full((13, 13), "background", dtype=object)
    assert estimate_motion(flat, flat) is None
