"""The safety shield and the agent memory (tileman.agent_state)."""
import numpy as np

from tileman.agent_state import (A_IDLE, A_LEFT, A_RIGHT, A_STRAIGHT, M_OWN, AgentState,
                                 geodesic)
from tileman.config import AgentStateConfig, GameConfig
from tileman.game import DOWN, LEFT, RIGHT, STOP, UP, TilemanGame
from tileman.observation import patch_from_game


def make(n=2, size=30):
    g = TilemanGame(n, GameConfig(width=size, height=size, n_bots=n - 1),
                    np.random.default_rng(0))
    g.owner.fill(0)
    g.trail.fill(0)
    for p in g.players:
        p.alive = False
    return g


def place(g, pid, y, x, d, r=1):
    p = g.players[pid]
    g.owner[y - r:y + r + 1, x - r:x + r + 1] = pid + 1
    p.pos, p.direction, p.alive, p.trail = (y, x), d, True, []


def run(g, st, moves, cfg_r=5):
    """Step player 0 through absolute moves (others stay still), feeding the state."""
    obs = None
    for d in moves:
        g.step({0: d, **{p.pid: STOP for p in g.players[1:]}})
        me = g.players[0]
        obs = st.update(patch_from_game(g, 0, cfg_r), me.pos, me.direction, None)
    return obs


def new_state(g):
    st = AgentState(AgentStateConfig(map_size=128))
    me = g.players[0]
    st.reset(me.pos, me.direction)
    st.update(patch_from_game(g, 0, 5), me.pos, me.direction, None)
    return st


def test_geodesic():
    free = np.ones((5, 5), bool)
    free[2, 1:4] = False
    src = np.zeros_like(free)
    src[0, 2] = True
    d = geodesic(free, src, 20)
    assert d[0, 2] == 0 and d[1, 2] == 1 and d[3, 2] == 7   # around the wall


def test_no_tail_biting():
    g = make(1)
    place(g, 0, 15, 15, UP)
    st = new_state(g)
    # out of base, then a tight U: left would hit our own trail
    obs = run(g, st, [UP, UP, UP, RIGHT, DOWN])
    assert g.players[0].direction == DOWN
    # heading down at (13,16): turning right (= west) leads onto the trail at (13,15)
    me = g.players[0]
    assert me.pos == (13, 16)
    assert not obs["mask"][A_RIGHT]          # west is our trail
    assert not obs["mask"][A_IDLE]           # no idling outside home


def test_memory_knows_home_out_of_view():
    g = make(1, size=60)
    place(g, 0, 30, 30, UP)
    st = new_state(g)
    run(g, st, [UP] * 12)                    # home is now out of the 11x11 view
    me = g.players[0]
    assert patch_from_game(g, 0, 5)[1].sum() == 0
    assert st.info["d_home"] < 10 ** 6       # still known from memory
    assert st.map[st._idx((30, 30))] == M_OWN


def test_close_loop_when_threatened():
    g = make(2)
    place(g, 0, 15, 10, RIGHT)               # base cols 9..11
    st = new_state(g)
    run(g, st, [RIGHT, RIGHT, RIGHT, DOWN])  # trail (15,12),(15,13),(15,14),(16,14)
    place(g, 1, 20, 13, UP)                  # enemy 5 tiles from our trail, home is 3 away
    me = g.players[0]
    obs = st.update(patch_from_game(g, 0, 5), me.pos, me.direction, None)
    assert st.info["threatened"] and st.info["mode"] == "close"
    # shortest way home from (16,14) heading down: turn right (= west)
    assert obs["mask"][A_RIGHT] and not obs["mask"][A_LEFT] and not obs["mask"][A_STRAIGHT]


def test_attack_when_home_is_too_far():
    g = make(2)
    place(g, 0, 15, 5, RIGHT)                # base cols 4..6
    st = new_state(g)
    run(g, st, [RIGHT] * 8)                  # head at (15,13), 7 tiles from home
    place(g, 1, 17, 13, LEFT, r=1)           # enemy base around (17,13)
    g.owner[16:19, 12:15] = 2
    # enemy left its base: its trail runs on row 20, its head 1 tile from our trail
    g.players[1].pos = (16, 11)
    g.trail[19:20, 12:16] = 2
    g.trail[17:19, 11] = 2
    me = g.players[0]
    obs = st.update(patch_from_game(g, 0, 5), me.pos, me.direction, None)
    assert st.info["threatened"]
    assert st.info["mode"] == "attack", st.info
    assert obs["mask"].sum() >= 1 and not obs["mask"][A_IDLE]
