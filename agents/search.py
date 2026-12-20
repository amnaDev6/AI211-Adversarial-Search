"""Adversarial search: minimax and alpha-beta pruning (AIMA Ch. 5).

All searchers return a SearchResult with the chosen move, its minimax value
and statistics (nodes visited, time).  The functions are written in the
explicit MAX-VALUE / MIN-VALUE form used in the textbook so they map one to
one onto the pseudocode in Fig. 5.3 (minimax) and Fig. 5.7 (alpha-beta).

Values are always from the point of view of the player who is to move at the
ROOT (called `me` below); that player is MAX inside the search.

Depth-limited search (Sec. 5.3): when `depth` plies have been searched and
the state is not terminal, the search stops and returns game.evaluate()
instead of the true utility (a "cutoff test").  depth=None means search to
the end of the game.
"""
import math
import time
from dataclasses import dataclass, field

# Move-ordering modes for alpha-beta.
ORDER_NONE = "none"      # actions in natural index order (0, 1, 2, ...)
ORDER_STATIC = "static"  # game-specific static order (e.g. centre first)
ORDER_EVAL = "eval"      # sort children by heuristic value (best first)


@dataclass
class SearchStats:
    nodes: int = 0          # number of states visited (calls to MAX/MIN-VALUE)
    cutoffs: int = 0        # number of alpha-beta prunings
    leaf_evals: int = 0     # heuristic evaluations at the depth limit
    terminals: int = 0      # terminal states reached
    elapsed: float = 0.0    # seconds


@dataclass
class SearchResult:
    move: object
    value: float
    stats: SearchStats = field(default_factory=SearchStats)


def _cutoff(game, state, depth, stats, me):
    """Shared terminal / depth-limit test.  Returns (stop?, value)."""
    if game.is_terminal(state):
        stats.terminals += 1
        return True, game.utility(state, me)
    if depth is not None and depth <= 0:
        stats.leaf_evals += 1
        return True, game.evaluate(state, me)
    return False, None


# ---------------------------------------------------------------------------
# Plain minimax (no pruning)
# ---------------------------------------------------------------------------
def minimax_search(game, state, depth=None):
    me = game.to_move(state)
    stats = SearchStats()
    t0 = time.perf_counter()

    def max_value(s, d):
        stats.nodes += 1
        stop, v = _cutoff(game, s, d, stats, me)
        if stop:
            return v, None
        best_v, best_a = -math.inf, None
        for a in game.actions(s):
            v2, _ = min_value(game.result(s, a), None if d is None else d - 1)
            if v2 > best_v:
                best_v, best_a = v2, a
        return best_v, best_a

    def min_value(s, d):
        stats.nodes += 1
        stop, v = _cutoff(game, s, d, stats, me)
        if stop:
            return v, None
        best_v, best_a = math.inf, None
        for a in game.actions(s):
            v2, _ = max_value(game.result(s, a), None if d is None else d - 1)
            if v2 < best_v:
                best_v, best_a = v2, a
        return best_v, best_a

    value, move = max_value(state, depth)
    stats.elapsed = time.perf_counter() - t0
    return SearchResult(move, value, stats)


# ---------------------------------------------------------------------------
# Alpha-beta pruning, with optional move ordering
# ---------------------------------------------------------------------------
def _ordered(game, state, mode, me, maximizing):
    """Return the actions of `state` in the order they should be searched."""
    if mode == ORDER_NONE:
        return game.actions(state)
    actions = game.ordered_actions(state)
    if mode == ORDER_STATIC:
        return actions
    if mode == ORDER_EVAL:
        # Score each child with a cheap one-ply look-ahead.  A child that ends
        # the game uses its true utility.  MAX wants high values first, MIN
        # wants low values first.  Python's sort is stable, so ties keep the
        # static (centre-first) order.
        def score(a):
            child = game.result(state, a)
            if game.is_terminal(child):
                return game.utility(child, me)
            return game.evaluate(child, me)
        return sorted(actions, key=score, reverse=maximizing)
    raise ValueError(f"unknown ordering mode {mode!r}")


def alphabeta_search(game, state, depth=None, ordering=ORDER_NONE):
    me = game.to_move(state)
    stats = SearchStats()
    t0 = time.perf_counter()

    def max_value(s, alpha, beta, d):
        stats.nodes += 1
        stop, v = _cutoff(game, s, d, stats, me)
        if stop:
            return v, None
        best_v, best_a = -math.inf, None
        for a in _ordered(game, s, ordering, me, maximizing=True):
            v2, _ = min_value(game.result(s, a), alpha, beta, None if d is None else d - 1)
            if v2 > best_v:
                best_v, best_a = v2, a
                alpha = max(alpha, best_v)
            if best_v >= beta:          # MIN above will never allow this
                stats.cutoffs += 1
                return best_v, best_a
        return best_v, best_a

    def min_value(s, alpha, beta, d):
        stats.nodes += 1
        stop, v = _cutoff(game, s, d, stats, me)
        if stop:
            return v, None
        best_v, best_a = math.inf, None
        for a in _ordered(game, s, ordering, me, maximizing=False):
            v2, _ = max_value(game.result(s, a), alpha, beta, None if d is None else d - 1)
            if v2 < best_v:
                best_v, best_a = v2, a
                beta = min(beta, best_v)
            if best_v <= alpha:         # MAX above will never allow this
                stats.cutoffs += 1
                return best_v, best_a
        return best_v, best_a

    value, move = max_value(state, -math.inf, math.inf, depth)
    stats.elapsed = time.perf_counter() - t0
    return SearchResult(move, value, stats)

