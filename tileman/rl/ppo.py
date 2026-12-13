"""Proximal Policy Optimisation (clipped objective, GAE, action masking)."""
from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn

from ..config import EnvConfig
from .model import ActorCritic, save_checkpoint, load_checkpoint
from .vec_env import VecEnv

OBS_KEYS = ("grid", "vec", "mask")


@dataclass
class PPOConfig:
    total_steps: int = 3_000_000
    n_envs: int = 32
    n_workers: int = 4
    n_steps: int = 128
    epochs: int = 3
    minibatch_size: int = 1024
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0
    save_every: int = 50          # updates
    torch_threads: int = 4


def _tensors(obs):
    return (torch.as_tensor(obs["grid"]), torch.as_tensor(obs["vec"]),
            torch.as_tensor(np.asarray(obs["mask"], bool)))


def train(env_cfg: EnvConfig, cfg: PPOConfig, out_dir: str, resume: str | None = None,
          log_fn=print) -> str:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"env": env_cfg.to_dict(), "ppo": asdict(cfg)}, f, indent=2)

    envs = VecEnv(env_cfg, cfg.n_envs, cfg.n_workers, seed=cfg.seed)
    if resume:
        model, _ = load_checkpoint(resume)
        model.train()
    else:
        model = ActorCritic.for_config(env_cfg.agent)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    log_fn(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    N, T = cfg.n_envs, cfg.n_steps
    obs = envs.reset()
    buf = {
        "grid": torch.zeros((T, N) + obs["grid"].shape[1:]),
        "vec": torch.zeros((T, N) + obs["vec"].shape[1:]),
        "mask": torch.zeros((T, N) + obs["mask"].shape[1:], dtype=torch.bool),
    }
    buf_act = torch.zeros((T, N), dtype=torch.long)
    buf_logp = torch.zeros((T, N))
    buf_rew = torch.zeros((T, N))
    buf_done = torch.zeros((T, N))
    buf_val = torch.zeros((T, N))

    ep_ret = np.zeros(N)
    recent = deque(maxlen=200)
    n_updates = cfg.total_steps // (N * T)
    log_file = open(os.path.join(out_dir, "progress.csv"), "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["update", "steps", "sps", "episodes", "mean_return", "mean_max_territory",
                     "mean_final_territory", "mean_kills", "mean_length", "win_rate",
                     "death_self", "death_wall", "death_killed", "death_head_on",
                     "close_share", "attack_share", "idle_share",
                     "pg_loss", "v_loss", "entropy"])
    t0 = time.time()
    global_step = 0
    best = -1e9
    idle_count = 0
    for update in range(1, n_updates + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1) / n_updates)
        model.eval()
        idle_count = 0
        for t in range(T):
            g, v, m = _tensors(obs)
            with torch.no_grad():
                a, logp, _, val = model.get_action_and_value(g, v, m)
            buf["grid"][t], buf["vec"][t], buf["mask"][t] = g, v, m
            buf_act[t], buf_logp[t], buf_val[t] = a, logp, val
            idle_count += int((a == 3).sum())
            obs, r, term, trunc, infos = envs.step(a.numpy())
            buf_rew[t] = torch.as_tensor(r)
            buf_done[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
            ep_ret += r
            for i, info in enumerate(infos):
                if info.get("final"):
                    modes = info.get("modes", {})
                    total = max(sum(modes.values()), 1)
                    recent.append({"ret": ep_ret[i], "close": modes.get("close", 0) / total,
                                   "attack": modes.get("attack", 0) / total,
                                   **{k: info[k] for k in ("max_territory", "territory", "kills",
                                                           "steps", "won", "death_cause")}})
                    ep_ret[i] = 0.0
            global_step += N

        with torch.no_grad():
            _, next_v = model(*_tensors(obs))
        adv = torch.zeros((T, N))
        last = torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else buf_val[t + 1]
            nonterm = 1.0 - buf_done[t]
            delta = buf_rew[t] + cfg.gamma * nv * nonterm - buf_val[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + buf_val

        flat = {k: b.reshape((-1,) + b.shape[2:]) for k, b in buf.items()}
        b_act, b_logp = buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)

        model.train()
        B = N * T
        for _ in range(cfg.epochs):
            perm = torch.randperm(B)
            for start in range(0, B, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                _, logp, ent, v = model.get_action_and_value(
                    flat["grid"][idx], flat["vec"][idx], flat["mask"][idx], b_act[idx])
                ratio = torch.exp(logp - b_logp[idx])
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                v_loss = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg_loss - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

        sps = global_step / (time.time() - t0)
        if recent:
            def m(k):
                return float(np.mean([e[k] for e in recent]))
            causes = [e["death_cause"] for e in recent]
            frac = {c: causes.count(c) / len(causes) for c in ("self", "wall", "killed", "head_on")}
            idle_share = idle_count / (N * T)
            writer.writerow([update, global_step, int(sps), len(recent), m("ret"), m("max_territory"),
                             m("territory"), m("kills"), m("steps"), m("won"),
                             frac["self"], frac["wall"], frac["killed"], frac["head_on"],
                             m("close"), m("attack"), idle_share,
                             pg_loss.item(), v_loss.item(), ent.mean().item()])
            log_file.flush()
            if update % 5 == 0 or update == 1:
                log_fn(f"upd {update}/{n_updates} steps {global_step} sps {int(sps)} | "
                       f"ret {m('ret'):.2f} maxTerr {m('max_territory'):.0f} "
                       f"len {m('steps'):.0f} kills {m('kills'):.2f} win {m('won'):.2f} | "
                       f"killed {frac['killed']:.2f} headon {frac['head_on']:.2f} "
                       f"self {frac['self']:.2f} | idle {idle_share:.2f} "
                       f"ent {ent.mean().item():.3f}")
            score = m("max_territory")
            if len(recent) >= 50 and score > best:
                best = score
                save_checkpoint(os.path.join(out_dir, "best.pt"), model, env_cfg.to_dict(),
                                {"steps": global_step, "score": score})
        if update % cfg.save_every == 0:
            save_checkpoint(os.path.join(out_dir, "last.pt"), model, env_cfg.to_dict(),
                            {"steps": global_step})
    final = os.path.join(out_dir, "last.pt")
    save_checkpoint(final, model, env_cfg.to_dict(), {"steps": global_step})
    log_file.close()
    envs.close()
    return final
