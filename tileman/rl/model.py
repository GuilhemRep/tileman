"""Actor-critic convolutional network over the egocentric observation."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ..observation import N_CHANNELS, N_SCALARS


def _init(layer, gain=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, view_radius: int = 12, n_actions: int = 3, hidden: int = 256):
        super().__init__()
        self.view_radius = view_radius
        S = 2 * view_radius + 1
        self.conv = nn.Sequential(
            _init(nn.Conv2d(N_CHANNELS, 16, 3, padding=1)), nn.ReLU(),
            _init(nn.Conv2d(16, 32, 3, stride=2, padding=1)), nn.ReLU(),
            _init(nn.Conv2d(32, 32, 3, stride=2, padding=1)), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, N_CHANNELS, S, S)).shape[1]
        self.trunk = nn.Sequential(
            _init(nn.Linear(n_flat + N_SCALARS, hidden)), nn.ReLU(),
            _init(nn.Linear(hidden, hidden)), nn.ReLU(),
        )
        self.pi = _init(nn.Linear(hidden, n_actions), gain=0.01)
        self.v = _init(nn.Linear(hidden, 1), gain=1.0)

    def forward(self, grid: torch.Tensor, scalars: torch.Tensor):
        h = self.trunk(torch.cat([self.conv(grid), scalars], dim=1))
        return self.pi(h), self.v(h).squeeze(-1)

    def get_action_and_value(self, grid, scalars, action=None):
        logits, value = self(grid, scalars)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    @torch.no_grad()
    def act(self, grid: np.ndarray, scalars: np.ndarray, deterministic: bool = True) -> int:
        """Single-observation convenience used by evaluation and the browser."""
        g = torch.as_tensor(grid, dtype=torch.float32).unsqueeze(0)
        s = torch.as_tensor(scalars, dtype=torch.float32).unsqueeze(0)
        logits, _ = self(g, s)
        if deterministic:
            return int(torch.argmax(logits, dim=1).item())
        return int(Categorical(logits=logits).sample().item())


def save_checkpoint(path: str, model: ActorCritic, env_cfg: dict, extra: dict | None = None):
    torch.save({"state_dict": model.state_dict(), "view_radius": model.view_radius,
                "env_config": env_cfg, **(extra or {})}, path)


def load_checkpoint(path: str, device: str = "cpu") -> tuple[ActorCritic, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ActorCritic(view_radius=ckpt["view_radius"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
