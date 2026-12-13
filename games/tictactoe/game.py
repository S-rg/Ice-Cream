"""Tic-tac-toe: 3x3, three in a row wins. Actions 0-8 are cells, row by row."""

from __future__ import annotations

import numpy as np

from tabletop_games._board import BoardGame


class TicTacToe(BoardGame):
    rows = cols = 3
    win_length = 3
    name = "tictactoe"

    def _num_actions(self) -> int:
        return 9

    def legal_mask(self) -> np.ndarray:
        if self.is_terminal():
            return np.zeros(9, dtype=bool)
        return (self.board.reshape(-1) == -1)

    def step(self, action: int) -> None:
        r, c = divmod(int(action), 3)
        if self.board[r, c] != -1 or self.is_terminal():
            raise ValueError(f"Illegal move {action}")
        self.board[r, c] = self.player
        self.moves += 1
        self.history.append(int(action))
        if self._check_win(r, c):
            self.winner = self.player
        self.player = 1 - self.player
