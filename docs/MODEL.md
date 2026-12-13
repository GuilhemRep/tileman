# Model card: `models/tileman_ppo_v1.pt`

An actor-critic neural network trained with PPO to play Tileman. All figures
below are read from the checkpoint and from `runs/ppo_v1/config.json`.

## Inputs

| input | shape | content |
|---|---|---|
| `grid` | 6 × 25 × 25 | Tiles within 12 of the head (view radius 12), rotated so the agent faces up. Channels: wall, own land, own trail, enemy land, enemy trail, enemy head (each 0/1). |
| `scalars` | 7 | On own land; visible own-trail length / 50; direction to nearest own tile (dy, dx, divided by 12); own land visible; closeness of nearest enemy head; enemy head visible. |

## Output

3 actions, relative to the current heading: turn left, go straight, turn right.
Play uses the most likely action. A separate value head estimates the expected
return; it is only used during training.

## Architecture and parameters

| layer | shape | output | parameters |
|---|---|---|---|
| Conv2d 3×3, stride 1, pad 1 + ReLU | 6 → 16 | 16 × 25 × 25 | 880 |
| Conv2d 3×3, stride 2, pad 1 + ReLU | 16 → 32 | 32 × 13 × 13 | 4,640 |
| Conv2d 3×3, stride 2, pad 1 + ReLU | 32 → 32 | 32 × 7 × 7 | 9,248 |
| Flatten, concat 7 scalars | | 1,575 | 0 |
| Linear + ReLU | 1,575 → 256 | 256 | 403,456 |
| Linear + ReLU | 256 → 256 | 256 | 65,792 |
| Policy head (Linear) | 256 → 3 | 3 logits | 771 |
| Value head (Linear) | 256 → 1 | 1 | 257 |
| **Total** | | | **485,044** |

Weights were initialised orthogonally (gain √2; policy head 0.01, value head
1.0) with zero biases. The checkpoint is 1.9 MB of float32 weights.

## Training hyperparameters (PPO)

| parameter | value |
|---|---|
| total environment steps | 2,500,000 (`best.pt` saved at 2,424,832) |
| parallel environments / worker processes | 32 / 4 |
| rollout length per environment | 128 (4,096 samples per update, 610 updates) |
| epochs per update | 3 |
| minibatch size | 1,024 |
| optimiser | Adam, lr 2.5e-4 linearly annealed to 0, eps 1e-5 |
| discount γ | 0.995 |
| GAE λ | 0.95 |
| clip range | 0.2 |
| entropy coefficient | 0.01 |
| value loss coefficient | 0.5 |
| max gradient norm | 0.5 |
| mirror augmentation | off |
| seed | 0 |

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
| death | −2, and −0.02 per tile owned (the land is lost) |
| tick at home with no trail | −0.002 |
| win | +5 |

## Performance

50 simulator episodes, deterministic play: average best territory 661 tiles
(28.7 % of the map), 7.4 kills, 991 steps; 3 wins. For comparison, the scripted
bot reaches 9.2 % and random play 1.2 %. See the README for the browser test.
