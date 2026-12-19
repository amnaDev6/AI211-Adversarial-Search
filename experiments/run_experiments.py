"""Run every experiment in the report and save CSV tables + PNG figures.

Usage (from the repository root):
    python -m experiments.run_experiments            # full run (~10-15 min)
    python -m experiments.run_experiments --quick    # smaller run (~1 min)

Outputs go to results/ (CSV) and figures/ (PNG).  All randomness is seeded,
so the node counts are reproducible exactly; times depend on the machine.
"""
import argparse
import csv
import math
import os
import random
import statistics as st
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from games.tictactoe import TicTacToe
from games.connect4 import ConnectFour
from agents.search import (minimax_search, alphabeta_search,
                           ORDER_NONE, ORDER_STATIC, ORDER_EVAL)
from agents.players import RandomAgent, SearchAgent, play_game

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

ALGOS = [  # (label, function returning SearchResult)
    ("Minimax", lambda g, s, d: minimax_search(g, s, d)),
    ("AB (no order)", lambda g, s, d: alphabeta_search(g, s, d, ORDER_NONE)),
    ("AB + centre order", lambda g, s, d: alphabeta_search(g, s, d, ORDER_STATIC)),
    ("AB + eval order", lambda g, s, d: alphabeta_search(g, s, d, ORDER_EVAL)),
]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def write_csv(name, header, rows):
    path = os.path.join(RES, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {os.path.relpath(path, ROOT)}")


def random_positions(game, n, min_plies, max_plies, seed):
    """n distinct, non-terminal positions reached by random play."""
    rng, out, seen = random.Random(seed), [], set()
    while len(out) < n:
        s = game.initial_state()
        for _ in range(rng.randint(min_plies, max_plies)):
            s = game.result(s, rng.choice(game.actions(s)))
            if game.is_terminal(s):
                break
        if not game.is_terminal(s) and s[0] not in seen:
            seen.add(s[0])
            out.append(s)
    return out


def ebf(nodes, depth):
    """Effective branching factor b* such that 1 + b* + ... + b*^d = nodes."""
    lo, hi = 1.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        total = sum(mid ** i for i in range(depth + 1))
        lo, hi = (mid, hi) if total < nodes else (lo, mid)
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
def exp1_tictactoe():
    """E1: full-depth search on Tic-Tac-Toe (exact game-tree)."""
    print("E1  Tic-Tac-Toe, full-depth search")
    g = TicTacToe()
    rows = []
    # (a) empty board
    for label, f in ALGOS:
        r = f(g, g.initial_state(), None)
        rows.append(["empty board", label, r.value, r.move, r.stats.nodes,
                     f"{r.stats.elapsed:.3f}"])
    # (b) 50 random positions after 1-4 plies: average nodes
    pos = random_positions(g, 50, 1, 4, seed=11)
    agg = {}
    for label, f in ALGOS:
        res = [f(g, s, None) for s in pos]
        agg[label] = res
        rows.append(["50 random pos. (mean)", label, "-", "-",
                     round(st.mean(r.stats.nodes for r in res)),
                     f"{st.mean(r.stats.elapsed for r in res):.4f}"])
    # value agreement check
    mm_vals = [r.value for r in agg["Minimax"]]
    agree = {lab: sum(a.value == b for a, b in zip(agg[lab], mm_vals))
             for lab in agg}
    write_csv("e1_tictactoe.csv",
              ["positions", "algorithm", "value", "move", "nodes", "time_s"], rows)
    print("  value agreement with minimax:", agree)
    return rows


def exp2_connect4_depth(depths, n_pos, max_minimax_depth):
    """E2: nodes and time vs depth on random Connect Four mid-game positions."""
    print(f"E2  Connect Four, depths {depths}, {n_pos} positions")
    g = ConnectFour()
    pos = random_positions(g, n_pos, 4, 12, seed=7)
    rows, summary = [], {}
    mismatches = 0
    for d in depths:
        mm_vals = None
        for label, f in ALGOS:
            if label == "Minimax" and d > max_minimax_depth:
                continue
            res = [f(g, s, d) for s in pos]
            nodes = [r.stats.nodes for r in res]
            times = [r.stats.elapsed for r in res]
            if label == "Minimax":
                mm_vals = [r.value for r in res]
            elif mm_vals is not None:
                mismatches += sum(r.value != v for r, v in zip(res, mm_vals))
            mean_n = st.mean(nodes)
            summary[(label, d)] = (mean_n, st.mean(times))
            rows.append([d, label, round(mean_n), round(st.median(nodes)),
                         f"{st.mean(times):.4f}", f"{ebf(mean_n, d):.2f}"])
            print(f"  d={d} {label:18s} nodes={mean_n:10.0f}  t={st.mean(times):.3f}s")
    write_csv("e2_connect4_depth.csv",
              ["depth", "algorithm", "mean_nodes", "median_nodes",
               "mean_time_s", "effective_branching"], rows)
    print(f"  alpha-beta vs minimax value mismatches: {mismatches}")

    # Figure: nodes vs depth (log scale)
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=200)
    for (label, _), c in zip(ALGOS, COLORS):
        xs = [d for d in depths if (label, d) in summary]
        ys = [summary[(label, d)][0] for d in xs]
        ax.plot(xs, ys, marker="o", ms=3, lw=1.3, color=c, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Search depth (plies)", fontsize=8)
    ax.set_ylabel("Mean nodes visited", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "c4_nodes_vs_depth.png"))
    plt.close(fig)
    return summary, mismatches


def exp3_matches(n_games, quick):
    """E3: playing strength in matches."""
    print("E3  Matches")
    rows = []
    # Tic-Tac-Toe: perfect agent vs random, both colours; perfect vs perfect.
    t = TicTacToe()
    for first in ("agent", "random"):
        w = d = l = 0
        for i in range(n_games):
            agent, rnd = SearchAgent(depth=None), RandomAgent(seed=1000 + i)
            if first == "agent":
                res = play_game(t, agent, rnd)
            else:
                res = -play_game(t, rnd, agent)
            w += res == 1; d += res == 0; l += res == -1
        rows.append(["TicTacToe", "AB(full)", "Random",
                     "agent first" if first == "agent" else "random first",
                     n_games, w, d, l])
    res = play_game(t, SearchAgent(depth=None), SearchAgent(depth=None))
    rows.append(["TicTacToe", "AB(full)", "AB(full)", "-", 1,
                 int(res == 1), int(res == 0), int(res == -1)])

    # Connect Four: depth-d alpha-beta (eval ordering) vs random.
    c = ConnectFour()
    for d in (1, 2, 4):
        w = dr = l = 0
        for i in range(n_games):
            agent, rnd = SearchAgent(depth=d, ordering=ORDER_EVAL), RandomAgent(seed=2000 + i)
            if i % 2 == 0:
                res = play_game(c, agent, rnd)
            else:
                res = -play_game(c, rnd, agent)
            w += res == 1; dr += res == 0; l += res == -1
        rows.append(["Connect4", f"AB(d{d})", "Random", "alternating", n_games, w, dr, l])

    # Connect Four: deeper vs shallower.  Two random opening moves per game
    # give variety (the agents themselves are deterministic).
    pairs = [(2, 1), (4, 2), (6, 4)] if not quick else [(2, 1), (4, 2)]
    for deep, shallow in pairs:
        w = dr = l = 0
        m = n_games
        for i in range(m):
            rng = random.Random(3000 + i)
            s = c.initial_state()
            for _ in range(2):
                s = c.result(s, rng.choice(c.actions(s)))
            a = SearchAgent(depth=deep, ordering=ORDER_EVAL)
            b = SearchAgent(depth=shallow, ordering=ORDER_EVAL)
            if i % 2 == 0:
                res = play_game(c, a, b, state=s)
            else:
                res = -play_game(c, b, a, state=s)
            w += res == 1; dr += res == 0; l += res == -1
        rows.append(["Connect4", f"AB(d{deep})", f"AB(d{shallow})", "alternating", m, w, dr, l])
    for r in rows:
        print("  ", r)
    write_csv("e3_matches.csv",
              ["game", "agent", "opponent", "first move", "games",
               "agent wins", "draws", "agent losses"], rows)
    return rows


def exp4_decision_quality(n_pos, ref_depth, depths):
    """E4: how often a shallow search picks the same move as a deep reference
    search (a proxy for decision quality; shows the horizon effect)."""
    print(f"E4  Move agreement with depth-{ref_depth} reference")
    g = ConnectFour()
    pos = random_positions(g, n_pos, 6, 16, seed=99)
    ref = [alphabeta_search(g, s, ref_depth, ORDER_EVAL) for s in pos]
    rows = []
    for d in depths:
        agree = blunder = 0
        for s, r in zip(pos, ref):
            mv = alphabeta_search(g, s, d, ORDER_EVAL).move
            agree += mv == r.move
            # "blunder": the reference search says the chosen move loses by force
            child_val = -alphabeta_search(g, g.result(s, mv), ref_depth - 1, ORDER_EVAL).value \
                if not g.is_terminal(g.result(s, mv)) else g.utility(g.result(s, mv), g.to_move(s))
            blunder += child_val <= -1_000_000 and r.value > -1_000_000
        rows.append([d, n_pos, agree, f"{100 * agree / n_pos:.1f}", blunder])
        print(f"  d={d}: agreement {agree}/{n_pos}, forced-loss moves {blunder}")
    write_csv("e4_move_agreement.csv",
              ["depth", "positions", "same_move", "agreement_pct", "forced_loss_moves"], rows)
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=200)
    ax.bar([str(r[0]) for r in rows], [float(r[3]) for r in rows], color="#55A868")
    ax.set_xlabel("Search depth (plies)", fontsize=8)
    ax.set_ylabel(f"% same move as depth {ref_depth}", fontsize=8)
    ax.set_ylim(0, 100)
    ax.tick_params(labelsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "c4_move_agreement.png"))
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller, faster run")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    exp1_tictactoe()
    if args.quick:
        exp2_connect4_depth([1, 2, 3, 4], 10, 4)
        exp3_matches(10, quick=True)
        exp4_decision_quality(20, 6, [1, 2, 4])
    else:
        exp2_connect4_depth([1, 2, 3, 4, 5, 6, 7, 8], 30, 6)
        exp3_matches(40, quick=False)
        exp4_decision_quality(60, 8, [1, 2, 3, 4, 5, 6])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
