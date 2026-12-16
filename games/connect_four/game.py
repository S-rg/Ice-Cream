"""Connect Four: a 6x7 grid, four in a row wins. Action c drops a stone in column c."""

from __future__ import annotations

import numpy as np

from tabletop_games._board import BoardGame


class ConnectFour(BoardGame):
    rows, cols = 6, 7
    win_length = 4
    name = "connect_four"

    def _num_actions(self) -> int:
        return 7

    def training_symmetries(self):
        """Transforms of a batch of training examples into equally valid ones: the left-right mirror.
        Each takes and returns ``(obs [B, 3, 6, 7], legal mask [B, 7], policy [B, 7])`` tensors."""
        return [lambda obs, mask, policy: (obs.flip(-1), mask.flip(-1), policy.flip(-1))]

    def tensor_game(self):
        """The batched-tensor version, for search on the GPU."""
        from tabletop_games.connect_four.tensor import TensorConnectFour

        return TensorConnectFour()

    def legal_mask(self) -> np.ndarray:
        if self.is_terminal():
            return np.zeros(7, dtype=bool)
        return self.board[0] == -1

    def step(self, action: int) -> None:
        c = int(action)
        if self.board[0, c] != -1 or self.is_terminal():
            raise ValueError(f"Illegal move {action}")
        r = self.rows - 1 - int(np.count_nonzero(self.board[:, c] != -1))  # lowest empty cell
        self.board[r, c] = self.player
        self.moves += 1
        self.history.append(c)
        if self._check_win(r, c):
            self.winner = self.player
        self.player = 1 - self.player
