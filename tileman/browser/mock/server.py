"""A local, browser-playable version of the simulator.

It exists to test the screenshot -> policy -> keyboard pipeline end to end
without depending on a third-party site: the page draws a player-centred view
on a <canvas>, reads the arrow keys, and the Python game runs in real time.

    python -m tileman mock-server --port 8765   # then open http://127.0.0.1:8765/
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from ...bots import LoopBot
from ...config import GameConfig
from ...game import STOP, TilemanGame

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_DIRS = {"up": 0, "right": 1, "down": 2, "left": 3, "stop": STOP}


class MockGame:
    def __init__(self, n_bots: int, tick_ms: int, seed: int):
        self.cfg = GameConfig(n_bots=n_bots)
        self.rng = np.random.default_rng(seed)
        self.tick_s = tick_ms / 1000.0
        self.lock = threading.Lock()
        self.status = "menu"           # menu | playing | dead
        self.game = TilemanGame(1 + n_bots, self.cfg, self.rng)
        self.game.reset()
        self.bots = [LoopBot(i, self.rng, self.cfg.bot_aggression, self.cfg.bot_max_excursion)
                     for i in range(1, 1 + n_bots)]
        self.wanted = None
        self.max_land = 0
        self.history = []
        threading.Thread(target=self._loop, daemon=True).start()

    def start(self):
        with self.lock:
            self.game.reset()
            for b in self.bots:
                b.reset()
            self.wanted = None
            self.max_land = self.game.territory(0)
            self.started = time.time()
            self.status = "playing"

    def _loop(self):
        while True:
            t = time.time()
            with self.lock:
                if self.status == "playing":
                    self._tick()
            time.sleep(max(0.0, self.tick_s - (time.time() - t)))

    def _tick(self):
        g = self.game
        dirs = {0: self.wanted if self.wanted is not None else g.players[0].direction}
        for b in self.bots:
            if g.players[b.pid].alive:
                dirs[b.pid] = b.act(g)
        ev = g.step(dirs)
        for pid in g.respawn_dead(b.pid for b in self.bots):
            self.bots[pid - 1].reset()
        if 0 in ev.died:
            self.status = "dead"
            self.history.append({"max_land": self.max_land, "ticks": g.tick,
                                 "cause": ev.died[0], "kills": g.players[0].kills})
        else:
            self.max_land = max(self.max_land, g.territory(0))

    def state(self) -> dict:
        with self.lock:
            g = self.game
            area = g.H * g.W
            return {
                "W": g.W, "H": g.H, "status": self.status, "tick": g.tick,
                "owner": g.owner.ravel().tolist(), "trail": g.trail.ravel().tolist(),
                "players": [{"pid": p.pid, "y": p.pos[0], "x": p.pos[1], "alive": p.alive}
                            for p in g.players],
                "score": round(100.0 * g.territory(0) / area, 2),
                "best": round(100.0 * self.max_land / area, 2),
                "kills": g.players[0].kills,
            }


def make_handler(mock: MockGame):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif self.path.startswith("/state"):
                self._send(200, json.dumps(mock.state()).encode())
            elif self.path.startswith("/history"):
                self._send(200, json.dumps(mock.history).encode())
            else:
                self._send(404, b"{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            data = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/input":
                d = KEY_DIRS.get(data.get("dir"))
                if d is not None:
                    with mock.lock:
                        mock.wanted = d
            elif self.path == "/start":
                mock.start()
            self._send(200, b"{}")
    return Handler


def serve(host: str, port: int, n_bots: int, tick_ms: int, seed: int, block: bool = True):
    mock = MockGame(n_bots, tick_ms, seed)
    httpd = ThreadingHTTPServer((host, port), make_handler(mock))
    if not block:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd, mock
    print(f"mock Tileman at http://{host}:{port}/")
    httpd.serve_forever()
