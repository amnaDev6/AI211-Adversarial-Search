MAX_PLAYER = 1   # 'X' in Tic-Tac-Toe, 'Red' in Connect Four
MIN_PLAYER = -1  # 'O' in Tic-Tac-Toe, 'Yellow' in Connect Four


class Game:
    name = "game"

    def initial_state(self):
        raise NotImplementedError

    def to_move(self, state):
        raise NotImplementedError

    def actions(self, state):
        raise NotImplementedError

    def result(self, state, action):
        raise NotImplementedError

    def is_terminal(self, state):
        raise NotImplementedError

    def utility(self, state, player):
        """Final payoff of a terminal state from `player`'s point of view."""
        raise NotImplementedError

    def evaluate(self, state, player):
        """Heuristic estimate for non-terminal states (depth-limited search).
          The default is 0 ("unknown"), which is fine for games that are
        always searched to the end, such as Tic-Tac-Toe.
        """
        return 0

    def ordered_actions(self, state):
        """Actions in a static 'most promising first' order (move ordering)."""
        return self.actions(state)

    def winner(self, state):
        """Return MAX_PLAYER, MIN_PLAYER, or 0 (draw / not finished)."""
        raise NotImplementedError

    def render(self, state):
        raise NotImplementedError
