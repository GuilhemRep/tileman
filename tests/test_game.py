import numpy as np

from tileman.config import EnvConfig, GameConfig
from tileman.env import TilemanEnv
from tileman.game import DOWN, LEFT, RIGHT, STOP, UP, TilemanGame, turn
from tileman.observation import OWN_LAND, ENEMY_HEAD, WALL, patch_from_game


def make_game(n=1, size=20):
    g = TilemanGame(n, GameConfig(width=size, height=size, n_bots=n - 1),
                    np.random.default_rng(0))
    g.owner.fill(0)
    g.trail.fill(0)
    return g


def place(g, pid, y, x, d, r=1):
    p = g.players[pid]
    g.owner[y - r:y + r + 1, x - r:x + r + 1] = pid + 1
    p.pos, p.direction, p.alive, p.trail = (y, x), d, True, []


def test_turn():
    assert turn(UP, 0) == LEFT and turn(UP, 1) == UP and turn(UP, 2) == RIGHT
    assert turn(LEFT, 2) == UP


def test_capture_encloses_area():
    g = make_game()
    place(g, 0, 10, 10, UP)  # base rows/cols 9..11
    path = [UP, UP, UP] + [RIGHT] * 4 + [DOWN] * 3 + [LEFT] * 3
    gained = 0
    for d in path:
        ev = g.step({0: d})
        assert not ev.died
        gained += ev.captured.get(0, 0)
    # loop: up to (7,10), right to (7,14), down to (10,14), left back into base
    assert g.trail.sum() == 0
    assert g.owner[8, 12] == 1 and g.owner[7, 14] == 1  # enclosed + trail cells
    assert gained == g.territory(0) - 9


def test_self_collision_and_wall():
    g = make_game()
    place(g, 0, 10, 10, UP)
    for d in [UP, UP, UP, RIGHT, DOWN]:
        assert not g.step({0: d}).died
    ev = g.step({0: LEFT})  # back onto own trail at (8,10)
    assert ev.died == {0: "self"}
    assert g.territory(0) == 0

    g = make_game()
    place(g, 0, 1, 1, UP)
    g.step({0: UP})
    ev = g.step({0: UP})
    assert ev.died == {0: "wall"}


def test_kill_by_crossing_trail():
    g = make_game(2)
    place(g, 0, 5, 5, RIGHT)
    place(g, 1, 12, 8, UP)
    for _ in range(4):
        g.step({0: RIGHT, 1: UP})
    # player 0 leaves a trail on row 5 (cols 7..9); player 1 runs up column 8
    for _ in range(4):
        ev = g.step({0: DOWN, 1: UP})
        if ev.died:
            break
    assert 0 in ev.died and ev.killer[0] == 1
    assert g.players[1].kills == 1


def test_reverse_is_ignored():
    g = make_game()
    place(g, 0, 10, 10, UP)
    g.step({0: DOWN})
    assert g.players[0].pos == (9, 10)


def test_observation_rotation():
    g = make_game(2)
    place(g, 0, 10, 10, RIGHT)
    place(g, 1, 10, 14, UP)
    patch = patch_from_game(g, 0, 5)
    assert patch[ENEMY_HEAD, 5, 9] == 1          # screen frame: enemy to the right
    from tileman.agent_state import AgentState
    st = AgentState()
    st.reset((10, 10), RIGHT)
    obs = st.update(patch, (10, 10), RIGHT, None)
    grid = obs["grid"]
    assert grid.shape == (9, 11, 11)
    assert grid[ENEMY_HEAD, 1, 5] == 1           # egocentric: enemy straight ahead
    assert grid[OWN_LAND, 5, 5] == 1
    # walls appear outside the map
    place(g, 0, 1, 1, UP)
    assert patch_from_game(g, 0, 5)[WALL, 0, 0] == 1


def test_env_runs_and_rewards():
    env = TilemanEnv(EnvConfig(), seed=3)
    obs, _ = env.reset(seed=3)
    assert obs["grid"].shape == env.observation_space["grid"].shape
    total, done, n = 0.0, False, 0
    while not done and n < 3000:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
        done = term or trunc
        n += 1
    assert done
    assert info["death_cause"] not in ("self", "wall")   # the shield prevents these


def test_idle_stays_in_place():
    g = make_game()
    place(g, 0, 10, 10, UP)
    g.step({0: STOP})
    assert g.players[0].pos == (10, 10) and g.players[0].alive
    g.step({0: UP})
    assert g.players[0].pos == (9, 10)
