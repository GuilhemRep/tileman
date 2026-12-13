"""Command line entry point: ``python -m tileman <command> ...``."""
from __future__ import annotations

import argparse
import json
import sys

from .config import EnvConfig


def _env_cfg(args) -> EnvConfig:
    cfg = EnvConfig()
    if getattr(args, "config", None):
        with open(args.config) as f:
            data = json.load(f)
        cfg = EnvConfig.from_dict(data.get("env", data))
    cfg = _env_cfg_override(cfg, args)
    if getattr(args, "view_radius", None) is not None:
        R = args.view_radius
        cfg.agent.view_radius = R
        cfg.agent.memory_radius = (3 * (2 * R + 1) - 1) // 2   # 3x coarser memory view
    if getattr(args, "no_shield", False):
        cfg.agent.shield = False
    return cfg


def _add_env_args(p):
    p.add_argument("--config", help="JSON file with an 'env' section (see configs/)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--n-bots", dest="n_bots", type=int)
    p.add_argument("--view-radius", dest="view_radius", type=int,
                   help="tiles visible on each side of the head (default 5 -> 11x11)")
    p.add_argument("--no-shield", dest="no_shield", action="store_true",
                   help="disable the rule-based safety shield (action masking)")
    p.add_argument("--max-steps", dest="max_steps", type=int)


def cmd_train(args):
    from .rl.ppo import PPOConfig, train
    cfg = PPOConfig(total_steps=args.steps, n_envs=args.n_envs, n_workers=args.workers,
                    lr=args.lr, seed=args.seed, ent_coef=args.ent_coef)
    if args.config:
        with open(args.config) as f:
            for k, v in json.load(f).get("ppo", {}).items():
                setattr(cfg, k, v)
    path = train(_env_cfg(args), cfg, args.out, resume=args.resume)
    print("saved", path)


def cmd_evaluate(args):
    from .evaluate import evaluate
    env_cfg = _env_cfg(args)
    if args.model and not args.config:
        from .rl.model import load_checkpoint
        _, ckpt = load_checkpoint(args.model)
        env_cfg = EnvConfig.from_dict(ckpt["env_config"])
        env_cfg = _env_cfg_override(env_cfg, args)
        if args.no_shield:
            env_cfg.agent.shield = False
    for kind in args.policies:
        res = evaluate(env_cfg, kind, args.episodes, args.model, args.seed,
                       deterministic=not args.stochastic)
        print(f"[{kind}] " + json.dumps(res))


def _env_cfg_override(cfg, args):
    for name in ("width", "height", "n_bots"):
        v = getattr(args, name, None)
        if v is not None:
            setattr(cfg.game, name, v)
    if getattr(args, "max_steps", None) is not None:
        cfg.max_steps = args.max_steps
    return cfg


def cmd_play(args):
    from .env import TilemanEnv
    from .evaluate import make_policy
    from .render import render_ansi, render_rgb, save_gif
    env_cfg = _env_cfg(args)
    if args.model:
        from .rl.model import load_checkpoint
        _, ckpt = load_checkpoint(args.model)
        env_cfg = _env_cfg_override(EnvConfig.from_dict(ckpt["env_config"]), args)
    env = TilemanEnv(env_cfg, seed=args.seed)
    policy = make_policy("model" if args.model else args.policy, env, args.model)
    obs, info = env.reset(seed=args.seed)
    frames = [render_rgb(env.game)]
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        done = term or trunc
        if args.gif:
            frames.append(render_rgb(env.game))
        if args.ascii:
            print("\033[H\033[2J" + render_ansi(env.game))
            print(info)
    print(json.dumps({k: info[k] for k in ("steps", "territory", "max_territory", "kills",
                                          "death_cause", "won")}))
    if args.gif:
        save_gif(frames[:: args.frame_skip], args.gif)
        print("wrote", args.gif)


def cmd_browser(args):
    from .browser.agent import run_browser_agent
    run_browser_agent(args)


def cmd_calibrate(args):
    from .browser.calibrate import calibrate
    calibrate(args)


def cmd_mock(args):
    from .browser.mock.server import serve
    serve(args.host, args.port, args.n_bots, args.tick_ms, args.seed)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tileman")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="train a PPO agent in the simulator")
    _add_env_args(p)
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--n-envs", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", help="checkpoint to continue from")
    p.add_argument("--out", default="runs/ppo")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate policies in the simulator")
    _add_env_args(p)
    p.add_argument("--model")
    p.add_argument("--policies", nargs="+", default=["model", "bot", "random"])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--stochastic", action="store_true")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("play", help="watch one episode (ASCII) or save a GIF")
    _add_env_args(p)
    p.add_argument("--model")
    p.add_argument("--policy", default="bot", choices=["bot", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gif")
    p.add_argument("--frame-skip", type=int, default=2)
    p.add_argument("--ascii", action="store_true")
    p.set_defaults(fn=cmd_play)

    p = sub.add_parser("browser", help="run a trained model in a real web browser")
    p.add_argument("--model", required=True)
    p.add_argument("--browser-config", required=True, help="JSON screen/controls config")
    p.add_argument("--url", help="override the URL from the browser config")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--games", type=int, default=1, help="games to play (restarts on death)")
    p.add_argument("--max-seconds", type=float, default=300)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--debug-dir", help="save screenshots + parsed grids here")
    p.add_argument("--log", default="browser_eval.jsonl")
    p.set_defaults(fn=cmd_browser)

    p = sub.add_parser("calibrate", help="screenshot a page and suggest color classes")
    p.add_argument("--url", required=True)
    p.add_argument("--browser-config", help="existing config (start actions are run)")
    p.add_argument("--out", default="calibration")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--wait", type=float, default=3.0)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("mock-server", help="serve a local browser version of the simulator")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--n-bots", type=int, default=4)
    p.add_argument("--tick-ms", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_mock)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
