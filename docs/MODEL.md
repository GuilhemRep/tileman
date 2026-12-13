# Model card: `models/tileman_ppo_v2.pt`

An actor-critic neural network trained with PPO to play Tileman, behind a
rule-based safety shield. All figures below are read from the checkpoint and
from the training run's config.

## What the agent sees

Built by `tileman/agent_state.py`, identically in the simulator and the browser.

| input | shape | content |
|---|---|---|
| `grid` local view | 6 × 11 × 11 | Tiles within 5 of the head, rotated so the agent faces up. Channels: wall, own land, own trail, enemy land, enemy trail, enemy head (each 0/1). |
| `grid` memory view | 3 × 11 × 11 | Remembered own land, own trail and walls within 16 tiles, pooled 3×3 (33×33 → 11×11), rotated the same way. |
| `vec` action history | 8 × 4 | Last 8 actions, one-hot, most recent first. |
| `vec` scalars | 12 | On own land; trail length / 50; ticks outside / 100; path distance home / 48; vector to the exit point (2); threatened; must close; must attack; nearest enemy distance to the trail / 48; idle; must flee. |
| `vec` mask | 4 | Actions the shield allows. |

The memory comes from dead reckoning: the agent integrates its own moves and
writes each view into a map, and fills enclosed areas on every capture. Enemy
heads seen in the last 12 ticks are still feared, assumed one tile closer per tick.

## Actions and shield

Actions: turn left, straight, turn right, idle (stand still; `e` in the game).

The shield masks actions before the network chooses:

1. Never a wall or its own trail. Never a pocket from which neither home nor open
   space can be reached. Avoid tiles a visible enemy head can also enter this tick.
2. Threatened (an enemy can reach the trail within home distance + 2):
   * home reachable first → only shortest paths home (close the loop);
   * otherwise → only moves toward the nearest visible enemy trail (attack);
   * no enemy trail visible → shortest path home (flee).
3. Idle only at home with no trail.

## Architecture and parameters

| layer | shape | output | parameters |
|---|---|---|---|
| Conv2d 3×3, stride 1, pad 1 + ReLU | 9 → 32 | 32 × 11 × 11 | 2,624 |
| Conv2d 3×3, stride 2, pad 1 + ReLU | 32 → 32 | 32 × 6 × 6 | 9,248 |
| Linear + ReLU (memory vector) | 48 → 64 | 64 | 3,136 |
| Concat (1,152 + 64) | | 1,216 | 0 |
| Linear + ReLU | 1,216 → 128 | 128 | 155,776 |
| Linear + ReLU | 128 → 128 | 128 | 16,512 |
| Policy head (Linear, masked) | 128 → 4 | 4 logits | 516 |
| Value head (Linear) | 128 → 1 | 1 | 129 |
| **Total** | | | **187,941** |

That is 2.6× fewer parameters than v1 (485,044). Weights were initialised
orthogonally (gain √2; policy head 0.01, value head 1.0) with zero biases. The
file is 0.76 MB. Disallowed actions get a logit of −10⁸.

## Training hyperparameters (PPO with action masking)

| parameter | value |
|---|---|
| total environment steps | 3,000,000 (this checkpoint: best average territory, at 2,699,264) |
| parallel environments / worker processes | 32 / 4 |
| rollout length per environment | 128 (4,096 samples per update, 732 updates) |
| epochs per update | 3 |
| minibatch size | 1,024 |
| optimiser | Adam, lr 2.5e-4 linearly annealed to 0, eps 1e-5 |
| discount γ | 0.995 |
| GAE λ | 0.95 |
| clip range | 0.2 |
| entropy coefficient | 0.01 |
| value loss coefficient | 0.5 |
| max gradient norm | 0.5 |
| seed | 0 |
| wall time | about 40 minutes on 4 CPU cores (~1,300 steps/s) |

## Environment used for training

| parameter | value |
|---|---|
| map | 48 × 48 |
| opponents | 4 scripted LoopBots (aggression 0.3, max loop side 10, respawn after 20 ticks) |
| starting territory | 5 × 5 |
| head-on collision | both players die |
| base fully eaten | player dies |
| episode limit | 2,000 steps |
| win | owning 50 % of the map |

## Reward

| event | reward |
|---|---|
| tile gained / lost | +0.02 / −0.02 |
| kill | +1 |
| death | −3, and −0.02 per tile owned (the land is lost) |
| tick at home with no trail | −0.001 |
| win | +5 |

## Performance

50 simulator episodes, deterministic play, same seeds for every policy. The
scripted bot and random play also run behind the shield.

| policy | best territory | kills | length | survived 2,000 steps | own-trail / wall / head-on deaths |
|---|---|---|---|---|---|
| random + shield | 4.2 % | 0.4 | 224 | 0 | 0 |
| scripted bot + shield | 13.6 % | 2.1 | 468 | 1 | 1 |
| v1 model (no shield) | 28.7 % | 7.4 | 991 | 13 (3 won) | 18 |
| **v2 model** | **27.0 %** | **9.8** | **1,339** | **22** | **0** |

All of v2's deaths were enemies crossing its trail. Over 10 games it went out
1,097 times, 8 tiles per trip on average (33 at most), and idled 1.6 % of the time.
