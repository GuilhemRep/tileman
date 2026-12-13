"""Single-agent Gymnasium environment: the learner (player 0) vs scripted bots."""
from __future__ import annotations

import dataclasses

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .agent_state import A_IDLE, N_ACTIONS, AgentState, obs_dims, turn
from .bots import LoopBot
from .config import EnvConfig
from .game import STOP, TilemanGame
from .observation import patch_from_game

AGENT = 0


class TilemanEnv(gym.Env):
    """Actions: 0 = turn left, 1 = straight, 2 = turn right, 3 = idle (stay).

    Observations: ``grid`` (local view + coarse memory, egocentric), ``vec``
    (action history, memory/threat features, action mask) and ``mask`` (the
    actions allowed by the safety shield). A disallowed action is replaced by
    an allowed one before it reaches the game.
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 10}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None,
                 seed: int | None = None):
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        grid_shape, vec_dim = obs_dims(self.cfg.agent)
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, grid_shape, np.float32),
            "vec": spaces.Box(-1.0, 1.0, (vec_dim,), np.float32),
            "mask": spaces.MultiBinary(N_ACTIONS),
        })
        self.action_space = spaces.Discrete(N_ACTIONS)
        self._rng = np.random.default_rng(seed)
        self.game = TilemanGame(1 + self.cfg.game.n_bots, self.cfg.game, self._rng)
        g = self.cfg.game
        # the simulator map is small: a smaller memory map is enough and faster
        size = 2 * max(g.width, g.height) + 4 * self.cfg.agent.shield_radius
        self.state = AgentState(dataclasses.replace(self.cfg.agent,
                                                    map_size=min(self.cfg.agent.map_size, size)))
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
        self.overrides = 0
        self.modes: dict[str, int] = {}
        me = self.game.players[AGENT]
        self.state.reset(me.pos, me.direction)
        self.last_action = None
        self.stopped = False
        self._last_obs = self._obs()
        return self._last_obs, self._info()

    def step(self, action: int):
        rc = self.cfg.reward
        me = self.game.players[AGENT]
        action = int(action)
        mask = self._last_obs["mask"]
        if not mask[action]:
            self.overrides += 1
            action = int(np.flatnonzero(mask)[0])
        mode = self.state.info.get("mode", "free")
        self.modes[mode] = self.modes.get(mode, 0) + 1
        if action == A_IDLE:
            directions = {AGENT: STOP}
        else:
            directions = {AGENT: turn(me.direction, action)}
        self.stopped = action == A_IDLE
        for bot in self.bots:
            if self.game.players[bot.pid].alive:
                directions[bot.pid] = bot.act(self.game)
        ev = self.game.step(directions)
        for pid in self.game.respawn_dead(b.pid for b in self.bots):
            self.bots[pid - 1].reset()
        self.steps += 1
        self.last_action = action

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
        self._last_obs = self._obs()
        info = self._info()
        info.update(death_cause=cause, won=won)
        return self._last_obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def _obs(self):
        me = self.game.players[AGENT]
        if not me.alive:
            grid_shape, vec_dim = obs_dims(self.cfg.agent)
            mask = np.ones(N_ACTIONS, bool)
            return {"grid": np.zeros(grid_shape, np.float32),
                    "vec": np.zeros(vec_dim, np.float32), "mask": mask}
        patch = patch_from_game(self.game, AGENT, self.cfg.agent.view_radius)
        return self.state.update(patch, me.pos, me.direction, self.last_action, self.stopped)

    def _info(self):
        area = self.game.H * self.game.W
        return {
            "territory": self.prev_territory,
            "territory_frac": self.prev_territory / area,
            "max_territory": self.max_territory,
            "kills": self.kills,
            "steps": self.steps,
            "overrides": self.overrides,
            "modes": dict(self.modes),
        }

    def render(self):
        from .render import render_ansi, render_rgb
        if self.render_mode == "ansi":
            return render_ansi(self.game)
        if self.render_mode == "rgb_array":
            return render_rgb(self.game)
        return None
