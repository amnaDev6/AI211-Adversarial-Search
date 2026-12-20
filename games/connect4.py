"""Connect Four on the standard 6-row x 7-column board.

State = (board, player).  board is a tuple of 42 cells stored row by row
with row 0 at the BOTTOM, so cell (r, c) is board[r * 7 + c].  An action
is a column index 0..6; the piece falls to the lowest empty row.
"""
from .base import Game, MAX_PLAYER, MIN_PLAYER

ROWS, COLS = 6, 7
WIN_SCORE = 1_000_000  # utility of a win; larger than any heuristic value

# Static ordering: centre column first, then outwards.  Centre columns take
# part in more 4-in-a-row windows, so they are usually the best moves.
CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]

SYMBOLS = {MAX_PLAYER: "X", MIN_PLAYER: "O", 0: "."}


def _build_windows():
    """All 69 groups of 4 cells that form a line (horizontal, vertical, 2 diagonals)."""
    windows = []
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = []
                for k in range(4):
                    rr, cc = r + dr * k, c + dc * k
                    if 0 <= rr < ROWS and 0 <= cc < COLS:
                        cells.append(rr * COLS + cc)
                if len(cells) == 4:
                    windows.append(tuple(cells))
    return windows


WINDOWS = _build_windows()
# For a fast win test after a move we only need the windows through that cell.
WINDOWS_THROUGH = {i: [w for w in WINDOWS if i in w] for i in range(ROWS * COLS)}

# Heuristic weights for a window that contains only one player's pieces.
WINDOW_WEIGHTS = {1: 1, 2: 10, 3: 50}
CENTER_WEIGHT = 6


class ConnectFour(Game):
    name = "connect4"

    def initial_state(self):
        # The third field caches the winner (0 = none yet) so that the
        # terminal test is O(1) instead of re-scanning the board.
        return (tuple([0] * (ROWS * COLS)), MAX_PLAYER, 0)

    def to_move(self, state):
        return state[1]

    def actions(self, state):
        board, _, win = state
        if win != 0:
            return []
        top = (ROWS - 1) * COLS
        return [c for c in range(COLS) if board[top + c] == 0]

    def ordered_actions(self, state):
        legal = set(self.actions(state))
        return [c for c in CENTER_ORDER if c in legal]

    def drop_row(self, board, col):
        for r in range(ROWS):
            if board[r * COLS + col] == 0:
                return r
        raise ValueError(f"column {col} is full")

    def result(self, state, action):
        board, player, _ = state
        r = self.drop_row(board, action)
        idx = r * COLS + action
        new_board = list(board)
        new_board[idx] = player
        win = 0
        for w in WINDOWS_THROUGH[idx]:
            if all(new_board[i] == player for i in w):
                win = player
                break
        return (tuple(new_board), -player, win)

    def winner(self, state):
        return state[2]

    def is_terminal(self, state):
        return state[2] != 0 or all(state[0][(ROWS - 1) * COLS + c] != 0 for c in range(COLS))

    def utility(self, state, player):
        # A small bonus for the number of empty cells makes the agent prefer
        # quicker wins and slower losses.
        empty = state[0].count(0)
        return state[2] * player * (WIN_SCORE + empty)

    def evaluate(self, state, player):
        """Heuristic value of a non-terminal state for `player`.

        Sum over all 69 windows of 4 cells: a window holding only `player`'s
        pieces scores +WINDOW_WEIGHTS[n], one holding only the opponent's
        pieces scores -WINDOW_WEIGHTS[n]; mixed windows are dead (0).
        Pieces in the centre column add CENTER_WEIGHT each.
        """
        board = state[0]
        score = 0
        for w in WINDOWS:
            mine = theirs = 0
            for i in w:
                v = board[i]
                if v == player:
                    mine += 1
                elif v == -player:
                    theirs += 1
            if mine and not theirs:
                score += WINDOW_WEIGHTS[mine]
            elif theirs and not mine:
                score -= WINDOW_WEIGHTS[theirs]
        for r in range(ROWS):
            v = board[r * COLS + 3]
            if v == player:
                score += CENTER_WEIGHT
            elif v == -player:
                score -= CENTER_WEIGHT
        return score

    def render(self, state):
        board = state[0]
        lines = []
        for r in reversed(range(ROWS)):
            lines.append(" ".join(SYMBOLS[board[r * COLS + c]] for c in range(COLS)))
        lines.append(" ".join(str(c) for c in range(COLS)))
        return "\n".join(lines)
