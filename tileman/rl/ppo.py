"""Proximal Policy Optimisation (clipped objective, GAE) for the Tileman env."""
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


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000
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
    mirror_augment: bool = False  # symmetry loss on left/right mirrored samples (2x cost)
    seed: int = 0
    save_every: int = 50          # updates
    torch_threads: int = 4


def _mirror(grid, scalars, actions):
    """Left/right reflection: flip columns, negate dx, swap left/right turns."""
    g = torch.flip(grid, dims=[3])
    s = scalars.clone()
    s[:, 3] = -s[:, 3]
    a = 2 - actions
    return g, s, a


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
        model = ActorCritic(view_radius=env_cfg.view_radius)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    N, T = cfg.n_envs, cfg.n_steps
    S = 2 * env_cfg.view_radius + 1
    obs = envs.reset()
    buf_grid = torch.zeros((T, N) + obs["grid"].shape[1:])
    buf_scal = torch.zeros((T, N) + obs["scalars"].shape[1:])
    buf_act = torch.zeros((T, N), dtype=torch.long)
    buf_logp = torch.zeros((T, N))
    buf_rew = torch.zeros((T, N))
    buf_done = torch.zeros((T, N))
    buf_val = torch.zeros((T, N))

    ep_ret = np.zeros(N)
    recent = deque(maxlen=200)
    n_updates = cfg.total_steps // (N * T)
    log_path = os.path.join(out_dir, "progress.csv")
    log_file = open(log_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["update", "steps", "sps", "episodes", "mean_return", "mean_max_territory",
                     "mean_final_territory", "mean_kills", "mean_length", "win_rate",
                     "death_self", "death_wall", "death_killed", "death_head_on",
                     "pg_loss", "v_loss", "entropy"])
    t0 = time.time()
    global_step = 0
    best = -1e9
    for update in range(1, n_updates + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1) / n_updates)
        model.eval()
        for t in range(T):
            g = torch.as_tensor(obs["grid"])
            s = torch.as_tensor(obs["scalars"])
            with torch.no_grad():
                a, logp, _, v = model.get_action_and_value(g, s)
            buf_grid[t], buf_scal[t], buf_act[t], buf_logp[t], buf_val[t] = g, s, a, logp, v
            obs, r, term, trunc, infos = envs.step(a.numpy())
            # bootstrap truncated episodes with the value of the final state is
            # skipped for simplicity: truncation is rare (max_steps is long)
            buf_rew[t] = torch.as_tensor(r)
            buf_done[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
            ep_ret += r
            for i, info in enumerate(infos):
                if info.get("final"):
                    recent.append({"ret": ep_ret[i], **{k: info[k] for k in
                                   ("max_territory", "territory", "kills", "steps", "won",
                                    "death_cause")}})
                    ep_ret[i] = 0.0
            global_step += N

        with torch.no_grad():
            _, next_v = model(torch.as_tensor(obs["grid"]), torch.as_tensor(obs["scalars"]))
        adv = torch.zeros((T, N))
        last = torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else buf_val[t + 1]
            nonterm = 1.0 - buf_done[t]
            delta = buf_rew[t] + cfg.gamma * nv * nonterm - buf_val[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + buf_val

        b_grid = buf_grid.reshape((-1,) + buf_grid.shape[2:])
        b_scal = buf_scal.reshape((-1,) + buf_scal.shape[2:])
        b_act, b_logp = buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)

        model.train()
        B = N * T
        for _ in range(cfg.epochs):
            perm = torch.randperm(B)
            for start in range(0, B, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                g, s, a = b_grid[idx], b_scal[idx], b_act[idx]
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                _, logp, ent, v = model.get_action_and_value(g, s, a)
                ratio = torch.exp(logp - b_logp[idx])
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                v_loss = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg_loss - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss
                if cfg.mirror_augment:
                    # symmetric twin: supervise mirrored policy towards same behaviour
                    mg, ms, ma = _mirror(g, s, a)
                    logits_m, v_m = model(mg, ms)
                    with torch.no_grad():
                        logits_o, _ = model(g, s)
                    target = torch.softmax(logits_o, -1).flip(-1)
                    sym = nn.functional.kl_div(torch.log_softmax(logits_m, -1), target,
                                               reduction="batchmean")
                    loss = loss + 0.5 * sym + cfg.vf_coef * 0.5 * ((v_m - b_ret[idx]) ** 2).mean()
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
            row = [update, global_step, int(sps), len(recent), m("ret"), m("max_territory"),
                   m("territory"), m("kills"), m("steps"), m("won"),
                   frac["self"], frac["wall"], frac["killed"], frac["head_on"],
                   pg_loss.item(), v_loss.item(), ent.mean().item()]
            writer.writerow(row)
            log_file.flush()
            if update % 5 == 0 or update == 1:
                log_fn(f"upd {update}/{n_updates} steps {global_step} sps {int(sps)} | "
                       f"ret {m('ret'):.2f} maxTerr {m('max_territory'):.0f} "
                       f"len {m('steps'):.0f} kills {m('kills'):.2f} win {m('won'):.2f} | "
                       f"self {frac['self']:.2f} wall {frac['wall']:.2f} "
                       f"killed {frac['killed']:.2f} | ent {float(ent.mean()):.3f}")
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
