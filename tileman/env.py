"""Single-agent Gymnasium environment: the learner (player 0) vs scripted bots."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .bots import LoopBot
from .config import EnvConfig
from .game import TilemanGame, turn
from .observation import N_CHANNELS, N_SCALARS, observe

AGENT = 0


class TilemanEnv(gym.Env):
    """Actions: 0 = turn left, 1 = go straight, 2 = turn right (relative)."""

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 10}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None,
                 seed: int | None = None):
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        S = 2 * self.cfg.view_radius + 1
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, (N_CHANNELS, S, S), np.float32),
            "scalars": spaces.Box(-1.0, 1.0, (N_SCALARS,), np.float32),
        })
        self.action_space = spaces.Discrete(3)
        self._rng = np.random.default_rng(seed)
        self.game = TilemanGame(1 + self.cfg.game.n_bots, self.cfg.game, self._rng)
        self.bots: list[LoopBot] = []
        self.steps = 0
        self.max_territory = 0

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.game.rng = self._rng
        g = self.cfg.game
        self.game.reset()
        self.bots = [LoopBot(i, self._rng, g.bot_aggression, g.bot_max_excursion)
                     for i in range(1, 1 + g.n_bots)]
        self.steps = 0
        self.prev_territory = self.game.territory(AGENT)
        self.max_territory = self.prev_territory
        self.kills = 0
        return self._obs(), self._info()

    def step(self, action: int):
        rc = self.cfg.reward
        me = self.game.players[AGENT]
        directions = {AGENT: turn(me.direction, int(action))}
        for bot in self.bots:
            if self.game.players[bot.pid].alive:
                directions[bot.pid] = bot.act(self.game)
        ev = self.game.step(directions)
        for pid in self.game.respawn_dead(b.pid for b in self.bots):
            self.bots[pid - 1].reset()
        self.steps += 1

        reward = 0.0
        terminated = False
        cause = None
        if AGENT in ev.died:
            cause = ev.died[AGENT]
            reward -= rc.death + rc.death_territory_factor * rc.territory * self.prev_territory
            terminated = True
            territory = 0
        else:
            territory = self.game.territory(AGENT)
            reward += rc.territory * (territory - self.prev_territory)
            if not me.trail and self.game.owner[me.pos] == me.code:
                reward -= rc.idle_in_base
            if me.trail:
                reward -= rc.trail_step
        new_kills = sum(1 for k in ev.killer.values() if k == AGENT)
        self.kills += new_kills
        reward += rc.kill * new_kills
        self.prev_territory = territory
        self.max_territory = max(self.max_territory, territory)

        won = False
        if not terminated and territory >= self.cfg.win_fraction * self.game.H * self.game.W:
            reward += rc.win_bonus
            terminated = won = True
        truncated = not terminated and self.steps >= self.cfg.max_steps
        info = self._info()
        info.update(death_cause=cause, won=won)
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def _obs(self):
        if not self.game.players[AGENT].alive:
            S = 2 * self.cfg.view_radius + 1
            return {"grid": np.zeros((N_CHANNELS, S, S), np.float32),
                    "scalars": np.zeros(N_SCALARS, np.float32)}
        grid, scalars = observe(self.game, AGENT, self.cfg.view_radius)
        return {"grid": grid, "scalars": scalars}

    def _info(self):
        area = self.game.H * self.game.W
        return {
            "territory": self.prev_territory,
            "territory_frac": self.prev_territory / area,
            "max_territory": self.max_territory,
            "kills": self.kills,
            "steps": self.steps,
        }

    def render(self):
        from .render import render_ansi, render_rgb
        if self.render_mode == "ansi":
            return render_ansi(self.game)
        if self.render_mode == "rgb_array":
            return render_rgb(self.game)
        return None
