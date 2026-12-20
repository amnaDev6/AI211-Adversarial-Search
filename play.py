"""Play against the agent in the terminal 
    python play.py tictactoe                 # perfect alpha-beta agent
    python play.py connect4 --depth 6        # depth-limited agent
    python play.py connect4 --depth 4 --human-second
    python play.py connect4 --watch --depth 4  # agent vs random, printed
"""
import argparse
from games.tictactoe import TicTacToe
from games.connect4 import ConnectFour
from agents.players import SearchAgent, RandomAgent, play_game
from agents.search import alphabeta_search, ORDER_EVAL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game", choices=["tictactoe", "connect4"])
    ap.add_argument("--depth", type=int, default=None,
                    help="search depth (default: full for Tic-Tac-Toe, 6 for Connect Four)")
    ap.add_argument("--human-second", action="store_true")
    ap.add_argument("--watch", action="store_true", help="agent vs random agent")
    args = ap.parse_args()

    game = TicTacToe() if args.game == "tictactoe" else ConnectFour()
    depth = args.depth if args.depth is not None else (None if args.game == "tictactoe" else 6)

    if args.watch:
        w = play_game(game, SearchAgent(depth=depth, ordering=ORDER_EVAL),
                      RandomAgent(), verbose=True)
        print({1: "Agent (X) wins", -1: "Random (O) wins", 0: "Draw"}[w])
        return

    human = -1 if args.human_second else 1
    state = game.initial_state()
    print(game.render(state), "\n")
    while not game.is_terminal(state):
        if game.to_move(state) == human:
            legal = game.actions(state)
            hint = "cell 0-8" if args.game == "tictactoe" else "column 0-6"
            try:
                mv = int(input(f"Your move ({hint}): "))
            except ValueError:
                continue
            if mv not in legal:
                print("Illegal move.")
                continue
        else:
            r = alphabeta_search(game, state, depth, ORDER_EVAL)
            mv = r.move
            print(f"Agent plays {mv}  (value {r.value}, {r.stats.nodes} nodes, "
                  f"{r.stats.elapsed:.2f}s)")
        state = game.result(state, mv)
        print(game.render(state), "\n")
    w = game.winner(state)
    print("Draw." if w == 0 else ("You win!" if w == human else "Agent wins."))


if __name__ == "__main__":
    main()
