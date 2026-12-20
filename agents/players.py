"""Agents (players) built on top of the search algorithms."""
import random

from .search import (alphabeta_search, minimax_search,
                     ORDER_NONE, ORDER_STATIC, ORDER_EVAL)


class RandomAgent:
    """Baseline: picks a uniformly random legal move."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.name = "Random"

    def choose(self, game, state):
        return self.rng.choice(game.actions(state))


class SearchAgent:
    """Picks the move returned by minimax / alpha-beta at a fixed depth.

    algorithm: "minimax" or "alphabeta"
    ordering:  "none", "static" or "eval" (alpha-beta only)
    depth:     ply limit, or None for full-depth search
    """

    def __init__(self, algorithm="alphabeta", depth=None, ordering=ORDER_STATIC):
        self.algorithm = algorithm
        self.depth = depth
        self.ordering = ordering
        self.total_nodes = 0
        self.total_time = 0.0
        self.moves = 0
        d = "full" if depth is None else f"d{depth}"
        if algorithm == "minimax":
            self.name = f"Minimax({d})"
        else:
            self.name = f"AlphaBeta({d},{ordering})"

    def search(self, game, state):
        if self.algorithm == "minimax":
            return minimax_search(game, state, self.depth)
        return alphabeta_search(game, state, self.depth, self.ordering)

    def choose(self, game, state):
        res = self.search(game, state)
        self.total_nodes += res.stats.nodes
        self.total_time += res.stats.elapsed
        self.moves += 1
        return res.move


def play_game(game, agent_max, agent_min, state=None, verbose=False):
    """Play one game.  agent_max moves first.  Returns the winner (+1/-1/0)."""
    if state is None:
        state = game.initial_state()
    while not game.is_terminal(state):
        agent = agent_max if game.to_move(state) == 1 else agent_min
        move = agent.choose(game, state)
        state = game.result(state, move)
        if verbose:
            print(f"{agent.name} plays {move}\n{game.render(state)}\n")
    return game.winner(state)


__all__ = ["RandomAgent", "SearchAgent", "play_game",
           "ORDER_NONE", "ORDER_STATIC", "ORDER_EVAL"]
