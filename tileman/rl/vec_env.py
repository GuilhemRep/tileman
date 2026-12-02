"""Minimal vectorised environments (in-process and multi-process) with auto-reset."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

from ..config import EnvConfig
from ..env import TilemanEnv


def _stack(obs_list):
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}


class _EnvGroup:
    """A list of envs stepped sequentially with auto-reset."""

    def __init__(self, cfg_dict: dict, seeds: list[int]):
        cfg = EnvConfig.from_dict(cfg_dict)
        self.envs = [TilemanEnv(cfg, seed=s) for s in seeds]

    def reset(self):
        return [e.reset()[0] for e in self.envs]

    def step(self, actions):
        out = []
        for env, a in zip(self.envs, actions):
            obs, r, term, trunc, info = env.step(int(a))
            if term or trunc:
                info = dict(info, final=True)
                obs, _ = env.reset()
            out.append((obs, r, term, trunc, info))
        return out


def _worker(remote, cfg_dict, seeds):
    group = _EnvGroup(cfg_dict, seeds)
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            remote.send(group.reset())
        elif cmd == "step":
            remote.send(group.step(data))
        elif cmd == "close":
            remote.close()
            break


class VecEnv:
    """``n_envs`` environments split across ``n_workers`` processes
    (``n_workers=0`` runs everything in-process)."""

    def __init__(self, cfg: EnvConfig, n_envs: int, n_workers: int = 0, seed: int = 0):
        self.n_envs = n_envs
        seeds = [seed + i for i in range(n_envs)]
        self.n_workers = n_workers
        cfg_dict = cfg.to_dict()
        if n_workers <= 0:
            self.group = _EnvGroup(cfg_dict, seeds)
            return
        self.splits = np.array_split(np.arange(n_envs), n_workers)
        ctx = mp.get_context("fork" if hasattr(mp, "get_context") else None)
        self.remotes, self.procs = [], []
        for idx in self.splits:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, cfg_dict, [seeds[i] for i in idx]),
                               daemon=True)
            proc.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(proc)

    def reset(self):
        if self.n_workers <= 0:
            return _stack(self.group.reset())
        for r in self.remotes:
            r.send(("reset", None))
        return _stack([o for r in self.remotes for o in r.recv()])

    def step(self, actions):
        if self.n_workers <= 0:
            results = self.group.step(actions)
        else:
            for r, idx in zip(self.remotes, self.splits):
                r.send(("step", actions[idx]))
            results = [x for r in self.remotes for x in r.recv()]
        obs, rew, term, trunc, infos = zip(*results)
        return (_stack(obs), np.array(rew, np.float32), np.array(term),
                np.array(trunc), list(infos))

    def close(self):
        if self.n_workers > 0:
            for r in self.remotes:
                r.send(("close", None))
            for p in self.procs:
                p.join(timeout=1)
