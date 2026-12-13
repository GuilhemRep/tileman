"""Evaluate a policy (trained model, scripted bot or random) in the simulator."""
from __future__ import annotations

import numpy as np

from .bots import LoopBot
from .config import EnvConfig
from .env import AGENT, TilemanEnv


def make_policy(kind: str, env: TilemanEnv, model_path: str | None = None,
                deterministic: bool = True):
    """Returns ``policy(obs) -> relative action``."""
    if kind == "random":
        # uniformly among the moves the shield allows (never idle unless forced)
        def random_policy(obs):
            allowed = np.flatnonzero(obs["mask"][:3])
            return int(env.np_random.choice(allowed)) if len(allowed) else 3
        return random_policy
    if kind == "bot":
        holder = {}

        def bot_policy(obs):
            if holder.get("game") is not env.game or holder.get("tick", 0) > env.game.tick:
                holder["bot"] = LoopBot(AGENT, np.random.default_rng(), 0.3,
                                        env.cfg.game.bot_max_excursion)
                holder["game"] = env.game
            holder["tick"] = env.game.tick
            d = holder["bot"].act(env.game)
            cur = env.game.players[AGENT].direction
            return {(cur - 1) % 4: 0, cur: 1, (cur + 1) % 4: 2}.get(d, 1)
        return bot_policy
    if kind == "model":
        from .rl.model import load_checkpoint
        model, _ = load_checkpoint(model_path)
        return lambda obs: model.act(obs, deterministic)
    raise ValueError(kind)


def evaluate(env_cfg: EnvConfig, kind: str, episodes: int = 50, model_path: str | None = None,
             seed: int = 1000, deterministic: bool = True) -> dict:
    env = TilemanEnv(env_cfg, seed=seed)
    policy = make_policy(kind, env, model_path, deterministic)
    stats = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ret = 0.0
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            done = term or trunc
        stats.append({"return": ret, "max_territory": info["max_territory"],
                      "final_territory": info["territory"], "kills": info["kills"],
                      "length": info["steps"], "won": info["won"],
                      "death": info["death_cause"] or ("win" if info["won"] else "timeout"),
                      "overrides": info["overrides"], "modes": info["modes"]})
    area = env_cfg.game.width * env_cfg.game.height
    out = {k: float(np.mean([s[k] for s in stats]))
           for k in ("return", "max_territory", "final_territory", "kills", "length", "won")}
    modes: dict[str, int] = {}
    for s_ in stats:
        for k, v in s_["modes"].items():
            modes[k] = modes.get(k, 0) + v
    total = max(sum(modes.values()), 1)
    out["shield_modes_pct"] = {k: round(100.0 * v / total, 2) for k, v in sorted(modes.items())}
    out["overrides_per_episode"] = float(np.mean([s_["overrides"] for s_ in stats]))
    out["max_territory_pct"] = 100.0 * out["max_territory"] / area
    deaths = [s["death"] for s in stats]
    out["outcomes"] = {d: deaths.count(d) for d in sorted(set(deaths))}
    out["episodes"] = episodes
    return out
