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
    death: float = 2.0               # fixed penalty on death
    death_territory_factor: float = 1.0  # also lose territory*coef*factor on death
    idle_in_base: float = 0.002      # penalty per tick spent at home with no trail
    win_bonus: float = 5.0
    trail_step: float = 0.0          # optional per-tick penalty while outside base

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EnvConfig:
    game: GameConfig = field(default_factory=GameConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    view_radius: int = 12            # observation window is (2R+1)^2, egocentric
    max_steps: int = 2000
    win_fraction: float = 0.5        # owning this fraction of the map = win

    def to_dict(self) -> dict:
        return {
            "game": self.game.to_dict(),
            "reward": self.reward.to_dict(),
            "view_radius": self.view_radius,
            "max_steps": self.max_steps,
            "win_fraction": self.win_fraction,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EnvConfig":
        return cls(
            game=GameConfig(**d.get("game", {})),
            reward=RewardConfig(**d.get("reward", {})),
            view_radius=d.get("view_radius", 12),
            max_steps=d.get("max_steps", 2000),
            win_fraction=d.get("win_fraction", 0.5),
        )
