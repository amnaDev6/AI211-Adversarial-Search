"""Tic-Tac-Toe on a 3x3 board.

State = (board, player) where board is a tuple of 9 cells (0 empty,
+1 = X = MAX, -1 = O = MIN) indexed row by row:

    0 | 1 | 2
    3 | 4 | 5
    6 | 7 | 8
"""
from .base import Game, MAX_PLAYER, MIN_PLAYER

LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
    (0, 4, 8), (2, 4, 6),              # diagonals
]

# Static move ordering: centre, then corners, then edges.  The centre and
# corners lie on more winning lines (4 and 3) than the edges (2).
STATIC_ORDER = [4, 0, 2, 6, 8, 1, 3, 5, 7]

SYMBOLS = {MAX_PLAYER: "X", MIN_PLAYER: "O", 0: "."}


class TicTacToe(Game):
    name = "tictactoe"

    def initial_state(self):
        return (tuple([0] * 9), MAX_PLAYER)

    def to_move(self, state):
        return state[1]

    def actions(self, state):
        board, _ = state
        if self.winner(state) != 0:
            return []
        return [i for i in range(9) if board[i] == 0]

    def ordered_actions(self, state):
        legal = set(self.actions(state))
        return [a for a in STATIC_ORDER if a in legal]

    def result(self, state, action):
        board, player = state
        if board[action] != 0:
            raise ValueError(f"cell {action} is occupied")
        new_board = list(board)
        new_board[action] = player
        return (tuple(new_board), -player)

    def winner(self, state):
        board, _ = state
        for a, b, c in LINES:
            if board[a] != 0 and board[a] == board[b] == board[c]:
                return board[a]
        return 0

    def is_terminal(self, state):
        return self.winner(state) != 0 or all(c != 0 for c in state[0])

    def utility(self, state, player):
        # +1 win, -1 loss, 0 draw (the classic AIMA payoffs).
        return self.winner(state) * player

    def evaluate(self, state, player):
        """Open-lines heuristic, only used if a depth limit is imposed."""
        board, _ = state
        score = 0
        for line in LINES:
            cells = [board[i] for i in line]
            if -player not in cells:
                score += cells.count(player)
            if player not in cells:
                score -= cells.count(-player)
        return score / 100.0  # keep it strictly inside (-1, 1)

    def render(self, state):
        board, _ = state
        rows = []
        for r in range(3):
            rows.append(" ".join(SYMBOLS[board[3 * r + c]] for c in range(3)))
        return "\n".join(rows)
