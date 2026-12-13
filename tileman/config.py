"""Configuration dataclasses for the Tileman simulator and RL environment."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class GameConfig:
    """Rules of the simulated territory-capture game."""

    width: int = 48
    height: int = 48
    n_bots: int = 4
    spawn_radius: int = 2            # starting territory is a (2r+1)^2 square
    respawn_delay: int = 20          # ticks before a dead bot respawns
    bot_aggression: float = 0.3      # probability a bot hunts nearby trails
    bot_max_excursion: int = 10      # max length of a bot's loop side
    head_on_both_die: bool = True    # heads colliding on the same cell kill both
    zero_territory_kills: bool = True  # a player whose base is fully eaten dies

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RewardConfig:
    """Reward shaping for the learning agent (player 0)."""

    territory: float = 0.02          # per tile gained (negative when lost)
    kill: float = 1.0
    death: float = 3.0               # fixed penalty on death (life comes first)
    death_territory_factor: float = 1.0  # also lose territory*coef*factor on death
    idle_in_base: float = 0.001      # penalty per tick spent at home with no trail
    win_bonus: float = 5.0
    trail_step: float = 0.0          # optional per-tick penalty while outside base

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AgentStateConfig:
    view_radius: int = 5        # local window (2R+1)^2 around the head
    memory_radius: int = 16     # coarse memory window, pooled to the view size
    history: int = 8            # previous actions fed to the network
    shield: bool = True
    shield_radius: int = 24     # path-finding window around the head
    threat_margin: int = 2      # threatened if enemy_dist <= home_dist + margin
    enemy_memory: int = 12      # ticks an unseen enemy head is still feared
    map_size: int = 1024        # dead-reckoned memory map (cells per side)

    @property
    def pool(self) -> int:
        S, M = 2 * self.view_radius + 1, 2 * self.memory_radius + 1
        if M % S:
            raise ValueError("2*memory_radius+1 must be a multiple of 2*view_radius+1")
        return M // S

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EnvConfig:
    game: GameConfig = field(default_factory=GameConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    agent: AgentStateConfig = field(default_factory=AgentStateConfig)
    max_steps: int = 2000
    win_fraction: float = 0.5        # owning this fraction of the map = win

    def to_dict(self) -> dict:
        return {
            "game": self.game.to_dict(),
            "reward": self.reward.to_dict(),
            "agent": self.agent.to_dict(),
            "max_steps": self.max_steps,
            "win_fraction": self.win_fraction,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EnvConfig":
        return cls(
            game=GameConfig(**d.get("game", {})),
            reward=RewardConfig(**d.get("reward", {})),
            agent=AgentStateConfig(**d.get("agent", {})),
            max_steps=d.get("max_steps", 2000),
            win_fraction=d.get("win_fraction", 0.5),
        )
