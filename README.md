# tileman-ai

A Python simulator of the **Tileman** territory-capture game (tileman.io / paper.io
style), a **PPO** agent trained with a convolutional neural network, and a
**Playwright browser bridge** that plays the real web game with the trained model.

```
simulator (numpy)  ──►  PPO training (PyTorch)  ──►  checkpoint .pt
                                                         │
web page ◄── keys ◄── policy ◄── shield + memory + view ◄─┘◄── screenshot parser
```

## Game rules simulated

* Square grid with walls. Every player starts on a 5×5 territory and moves one tile
  per tick; it can turn left/right but not reverse.
* Outside its territory a player leaves a **trail**. Coming back home turns the
  trail **and every tile it encloses** (enemy land included) into its territory.
  Walls never close a loop.
* You die if you hit a wall, touch your own trail, someone crosses your trail
  (they get the kill), you collide head-on, or your whole base gets eaten.
  A dead player's land disappears.
* Opponents are scripted `LoopBot`s: they draw rectangular loops, rush home when an
  enemy gets close, and sometimes hunt nearby trails. They respawn after death.

All of this lives in `tileman/game.py` and `tileman/bots.py`; the rules you may want
to match to the real game are in `GameConfig` (`tileman/config.py`).

## The agent

Three parts, shared by the simulator and the browser (`tileman/agent_state.py`):

* **View.** 11×11 tiles: 5 on each side of the head (a window has to be odd to be
  centred). It is **rotated so the agent always faces up**, with 6 channels: wall,
  own land, own trail, enemy land, enemy trail, enemy heads.
* **Memory.** The agent dead-reckons its position from its own moves and keeps a
  map of everything it has seen, updated on each capture. From it the network gets:
  * a coarse 33×33 view of remembered own land, own trail and walls, pooled to 11×11;
  * its last 8 actions;
  * trail length and time spent outside;
  * the path distance home and the vector to the point where it left its base;
  * threat and shield state.

  This is how it knows where home is and how to close a loop with a 5-tile view.
* **Shield.** A rule layer that masks the actions the network may choose. Life
  comes first:
  1. Never step onto a wall or its own trail. Never step into a pocket from which
     home (or open space) can't be reached. Avoid tiles a visible enemy head can
     also enter this tick (head-on).
  2. **Under threat** (an enemy head, seen now or in the last 12 ticks, can reach
     the trail about as fast as the agent can get home):
     * if the agent gets home strictly first, it must take a shortest path home
       and close the loop;
     * otherwise it must **attack**: head for the nearest visible enemy trail to
       kill that player;
     * if no enemy trail is visible, it flees home.
  3. **Idle** (stand still; the `e` key in the game) is only allowed at home.

  The mask is applied during training too, so the network learns within these rules.

* **Actions**: turn left, straight, turn right, idle.
* **Reward**: +0.02 per tile gained, +1 per kill, −3 and minus the value of the
  land on death, −0.001 per tick at home with no trail, +5 for owning half the map.
  See `RewardConfig`.
* **Network** (`tileman/rl/model.py`): 2 conv layers on the 9×11×11 grid, a
  48-input dense layer for the memory vector, then 2×128 dense layers, a policy
  head over the allowed actions and a value head. 187,941 parameters. See the
  [model card](docs/MODEL.md).
* **Algorithm** (`tileman/rl/ppo.py`): PPO with action masking, clipping, GAE,
  multi-process environments and learning-rate annealing. Logs to
  `runs/<name>/progress.csv` and saves `best.pt` and `last.pt`.

## Results (included model)

`models/tileman_ppo_v2.pt` ([model card](docs/MODEL.md)) was trained for 3M steps
(about 40 minutes on 4 CPU cores) on a 48×48 map against 4 bots. Simulator
benchmark (`evaluate`, 50 episodes, same seeds; the bot and random play also run
behind the shield):

| policy | best territory (avg) | kills / episode | episode length | survived 2,000 steps | own-trail / wall / head-on deaths |
|---|---|---|---|---|---|
| random + shield | 4.2 % | 0.4 | 224 | 0 / 50 | 0 |
| scripted LoopBot + shield | 13.6 % | 2.1 | 468 | 1 / 50 | 1 |
| v1 model (25×25 view, no memory, no shield) | 28.7 % | 7.4 | 991 | 13 / 50 | 18 |
| **v2 model** | **27.0 %** | **9.8** | **1,339** | **22 / 50** | **0** |

v2 survives longer and kills more for the same territory. It never dies by its own
mistakes: every death was an enemy crossing its trail. It makes short, safe loops:
8 tiles per trip outside on average, 33 at most. It idles 1.6 % of the time.
The training curve is in `docs/training_progress_v2.csv`.

Browser test: the model played 12 minutes in headless Chromium against the mock
page, using only screenshot parsing and keys. The first game lasted 1,843 ticks
and reached 35 % of the map with 14 kills; the second lasted 989 ticks, reached
25 % and made 10 kills; the third was still alive at the end. Each decision took
about 10 ms, and the shield's close, attack and flee modes all triggered in the browser.

![agent](docs/agent.gif)

*Blue is the agent. Lighter tiles are trails.*

The previous model (v1) is kept on the git branch `v1`; its checkpoint does not load in
this version.

## Install

```bash
pip install -e .[browser,dev]
```

```bash
python -m playwright install chromium
```

## Train

```bash
python -m tileman train --steps 3000000 --n-envs 32 --workers 4 --out runs/ppo
```

On 4 CPU cores this runs at about 1,300 steps/s, so 3M steps take about 40 minutes.
Useful flags: `--n-bots`, `--width/--height`, `--view-radius`, `--no-shield`,
`--resume runs/ppo/last.pt`, `--config configs/train_default.json` (env + PPO
hyper-parameters).
To make the agent stronger, train longer and then fine-tune with more bots:
`--resume runs/ppo/best.pt --n-bots 6 --out runs/ppo_hard`.

## Evaluate in the simulator

```bash
python -m tileman evaluate --model models/tileman_ppo_v2.pt --episodes 100 --policies model bot random
```

This compares the model to a scripted bot and to random play using the same
opponents and seeds. It reports return, max and final territory, kills, episode
length, win rate and how episodes ended.

Watch a game:

```bash
python -m tileman play --model models/tileman_ppo_v2.pt --gif agent.gif
```

Use `--ascii` instead of `--gif` to watch in the terminal.

## Play in a web browser

### 1. Check the whole pipeline on the local mock game

`mock-server` serves a browser version of the simulator: a player-centred
`<canvas>`, arrow-key controls, `e` to stand still, and Play / Game-over buttons. It is the reference
for checking that screenshot parsing, timing and key presses work.

```bash
python -m tileman mock-server --port 8765
```

```bash
python -m tileman browser --model models/tileman_ppo_v2.pt --browser-config configs/browser_mock.json --games 5
```

Each game appends a line to `browser_eval.jsonl`. `curl 127.0.0.1:8765/history`
gives the server-side results: best territory, ticks, kills and cause of death.

### 2. Configure the real game

The real site's pixels, tile size, colours and menus are not known in advance, so
the bridge is driven by a JSON file. Start from
`configs/browser_tileman_io.template.json`:

```bash
python -m tileman calibrate --url https://tileman.io/ --out calibration
```

This saves `calibration/canvas.png` and `report.json`, which contain the dominant
colours, the colour under the screen centre (your head) and an estimated tile size.
Then set:

| key | meaning |
|---|---|
| `canvas_selector` | CSS selector of the game canvas |
| `cell_px` | tile size in screenshot pixels (zoom affects it) |
| `center_offset` | head position relative to the canvas centre, `[x, y]` px |
| `colors` | RGB lists per class: `background`, `wall`, `own_land`, `own_trail`, `own_head`, `enemy_land`, `enemy_trail`, `enemy_head` |
| `unknown_as` | class for colours that match nothing (default `enemy_land`) |
| `auto_own_colors` | learn your head and land colour at spawn and your trail colour when you first leave home |
| `start_actions` / `restart_actions` | small DSL: `{"click": sel}`, `{"fill": [sel, text]}`, `{"press": key}`, `{"wait": ms}`, `{"wait_for": sel}`, `{"click_xy": [x, y]}` |
| `death_selector` / `death_by_missing_head` | how to detect a game over |
| `capture` | `screenshot` (works everywhere) or `canvas_js` (faster, 2D canvas only) |
| `sync`, `tick_ms` | `change` decides once per game tick by waiting for the view to shift; `timer` decides every `tick_ms` |
| `score_selector` | element whose text is logged as the score |
| `keys` | arrow keys per direction, and `idle` (default `e`) |

Then check what the agent sees:

```bash
python -m tileman browser --model models/tileman_ppo_v2.pt --browser-config configs/my_tileman.json --games 1 --debug-dir debug
```

`debug/step_*.txt` contains the dead-reckoned position, the action, the shield
state and the parsed grid as ASCII: `#` own land, `+` own trail,
`@` head, `e` enemy land, `t` enemy trail, `E` enemy head, `X` wall, `.` empty.
When it looks right, run several games and compare the logged scores.

### Sim-to-real gaps to watch

* **Tile size and camera.** The parser assumes a camera that follows the head and
  a fixed tile size. If the real game scrolls smoothly, sample at tile centres
  (`sample_px` small) and use `sync: change`.
* **Heading.** The bridge doesn't trust its own key presses. It measures the
  actual direction from how the view shifts between frames (`estimate_motion`), so
  ignored keys such as a reversal at spawn don't confuse the agent.
* **Dead reckoning.** The memory map is built from the agent's own moves: one
  tile each time the view shifts, or each `tick_ms` in an empty area where nothing
  shifts. Check `tick_ms` against the real game's speed, or the memory drifts.
* **Timing.** The policy must decide before every move. Check `mean_decision_ms`
  in the log; `canvas_js` capture is about 3× faster than screenshots.
* **Rules.** Match `GameConfig` to the real game (map size, head-on rule, number
  of opponents) and retrain. Real players are better than the bots, so expect
  lower scores than in the simulator.
* **Colours.** Real games often use skins and gradients. Add every variant to
  `colors` or raise `color_tolerance`. Enemy trails that can't be told apart from
  enemy land make the agent miss kills, but don't make it unsafe.

## Tests

```bash
python -m pytest -q
```

The tests cover capture/fill, deaths, kills, idling, observation rotation, the
shield (no tail biting, memory of home out of view, closing the loop under threat,
attacking when home is too far), the env loop, and a browser test that renders the mock page in Chromium and checks that the
parsed tiles match the simulator state.

## Layout

```
tileman/
  config.py        GameConfig, RewardConfig, AgentStateConfig, EnvConfig
  game.py          multi-player engine
  bots.py          scripted opponents
  observation.py   local view patch (shared by sim and browser)
  agent_state.py   memory map, safety shield, network inputs (shared)
  env.py           Gymnasium env: agent vs bots
  render.py        ASCII / RGB / GIF
  evaluate.py      model vs bot vs random benchmark
  rl/              model.py, ppo.py, vec_env.py
  browser/         screen.py (parser + config), agent.py (Playwright loop),
                   calibrate.py, mock/ (local web version of the game)
configs/           training and browser configs
tests/
```
