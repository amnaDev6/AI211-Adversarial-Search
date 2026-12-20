"""Correctness tests.  Run with:  python -m pytest -q"""
import random

from games.tictactoe import TicTacToe
from games.connect4 import ConnectFour
from agents.search import (minimax_search, alphabeta_search,
                           ORDER_NONE, ORDER_STATIC, ORDER_EVAL)
from agents.players import RandomAgent, SearchAgent, play_game


def random_position(game, plies, rng):
    s = game.initial_state()
    for _ in range(plies):
        if game.is_terminal(s):
            break
        s = game.result(s, rng.choice(game.actions(s)))
    return s


# ---------------- game rules ----------------
def test_tictactoe_win_detection():
    g = TicTacToe()
    s = g.initial_state()
    for a in [0, 3, 1, 4, 2]:       # X takes the top row
        s = g.result(s, a)
    assert g.winner(s) == 1 and g.is_terminal(s)
    assert g.utility(s, 1) == 1 and g.utility(s, -1) == -1


def test_connect4_vertical_and_diagonal_win():
    g = ConnectFour()
    s = g.initial_state()
    for a in [0, 1, 0, 1, 0, 1, 0]:  # X stacks four in column 0
        s = g.result(s, a)
    assert g.winner(s) == 1
    s = g.initial_state()
    for a in [0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3]:  # X diagonal (0,0)-(3,3)
        s = g.result(s, a)
    assert g.winner(s) == 1


def test_connect4_full_column_illegal():
    g = ConnectFour()
    s = g.initial_state()
    for _ in range(6):
        s = g.result(s, 0)
    assert 0 not in g.actions(s)


# ---------------- search correctness ----------------
def test_tictactoe_empty_board_is_draw():
    g = TicTacToe()
    r = alphabeta_search(g, g.initial_state(), None, ORDER_STATIC)
    assert r.value == 0


def test_tictactoe_full_minimax_node_count():
    # The full Tic-Tac-Toe game tree has 549,946 nodes (incl. the root).
    g = TicTacToe()
    r = minimax_search(g, g.initial_state())
    assert r.value == 0
    assert r.stats.nodes == 549_946


def test_alphabeta_equals_minimax_tictactoe():
    g, rng = TicTacToe(), random.Random(1)
    for _ in range(30):
        s = random_position(g, rng.randint(1, 6), rng)
        if g.is_terminal(s):
            continue
        mm = minimax_search(g, s)
        for order in (ORDER_NONE, ORDER_STATIC, ORDER_EVAL):
            ab = alphabeta_search(g, s, None, order)
            assert ab.value == mm.value
            assert ab.stats.nodes <= mm.stats.nodes


def test_alphabeta_equals_minimax_connect4():
    g, rng = ConnectFour(), random.Random(2)
    for _ in range(10):
        s = random_position(g, rng.randint(4, 12), rng)
        if g.is_terminal(s):
            continue
        mm = minimax_search(g, s, depth=4)
        for order in (ORDER_NONE, ORDER_STATIC, ORDER_EVAL):
            ab = alphabeta_search(g, s, 4, order)
            assert ab.value == mm.value


def test_connect4_takes_immediate_win_and_blocks():
    g = ConnectFour()
    s = g.initial_state()
    for a in [3, 0, 3, 0, 3, 1]:     # X has three in column 3, X to move
        s = g.result(s, a)
    assert alphabeta_search(g, s, 4, ORDER_EVAL).move == 3
    s = g.initial_state()
    for a in [3, 0, 3, 0, 3]:        # O must block column 3
        s = g.result(s, a)
    assert alphabeta_search(g, s, 4, ORDER_EVAL).move == 3


def test_perfect_tictactoe_never_loses_to_random():
    g = TicTacToe()
    for seed in range(20):
        w = play_game(g, SearchAgent(depth=None), RandomAgent(seed))
        assert w in (0, 1)
        w = play_game(g, RandomAgent(seed), SearchAgent(depth=None))
        assert w in (0, -1)
