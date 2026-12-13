"""Small actor-critic network with action masking.

Inputs: ``grid`` (local view + coarse memory, egocentric, 9 x 11 x 11) and
``vec`` (previous actions, memory/threat features, shield mask). Output: logits
over left / straight / right / idle (disallowed actions are masked out) and a
state value.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ..agent_state import N_ACTIONS, obs_dims
from ..config import AgentStateConfig

MASKED = -1e8


def _init(layer, gain=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, grid_shape=(9, 11, 11), vec_dim=48, n_actions: int = N_ACTIONS,
                 hidden: int = 128):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.vec_dim = vec_dim
        C = grid_shape[0]
        self.conv = nn.Sequential(
            _init(nn.Conv2d(C, 32, 3, padding=1)), nn.ReLU(),
            _init(nn.Conv2d(32, 32, 3, stride=2, padding=1)), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, *grid_shape)).shape[1]
        self.vec_net = nn.Sequential(_init(nn.Linear(vec_dim, 64)), nn.ReLU())
        self.trunk = nn.Sequential(
            _init(nn.Linear(n_flat + 64, hidden)), nn.ReLU(),
            _init(nn.Linear(hidden, hidden)), nn.ReLU(),
        )
        self.pi = _init(nn.Linear(hidden, n_actions), gain=0.01)
        self.v = _init(nn.Linear(hidden, 1), gain=1.0)

    @classmethod
    def for_config(cls, agent_cfg: AgentStateConfig) -> "ActorCritic":
        g, v = obs_dims(agent_cfg)
        return cls(grid_shape=g, vec_dim=v)

    def forward(self, grid, vec, mask=None):
        h = self.trunk(torch.cat([self.conv(grid), self.vec_net(vec)], dim=1))
        logits = self.pi(h)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), MASKED)
        return logits, self.v(h).squeeze(-1)

    def get_action_and_value(self, grid, vec, mask, action=None):
        logits, value = self(grid, vec, mask)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    @torch.no_grad()
    def act(self, obs: dict, deterministic: bool = True) -> int:
        """Single-observation convenience used by evaluation and the browser."""
        g = torch.as_tensor(obs["grid"], dtype=torch.float32).unsqueeze(0)
        v = torch.as_tensor(obs["vec"], dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(np.asarray(obs["mask"], bool)).unsqueeze(0)
        logits, _ = self(g, v, m)
        if deterministic:
            return int(torch.argmax(logits, dim=1).item())
        return int(Categorical(logits=logits).sample().item())


def save_checkpoint(path: str, model: ActorCritic, env_cfg: dict, extra: dict | None = None):
    torch.save({"state_dict": model.state_dict(), "grid_shape": model.grid_shape,
                "vec_dim": model.vec_dim, "env_config": env_cfg, **(extra or {})}, path)


def load_checkpoint(path: str, device: str = "cpu") -> tuple[ActorCritic, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "grid_shape" not in ckpt:
        raise ValueError(f"{path} is a checkpoint of the old (v1) model, which is not "
                         "compatible with this version; retrain or use the git branch v1")
    model = ActorCritic(grid_shape=ckpt["grid_shape"], vec_dim=ckpt["vec_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
