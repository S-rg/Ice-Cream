"""Shared code for two-player grid games (tic-tac-toe, Connect Four)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from tabletop_rl.core.game import TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box


class BoardGame(Game):
    """Two players on a ``rows x cols`` grid; player 0 moves first."""

    rows: int
    cols: int
    name: str

    def __init__(self) -> None:
        self.spec = GameSpec(
            name=self.name,
            num_players=2,
            num_actions=self._num_actions(),
            obs_space=Box((3, self.rows, self.cols)),
            privileged_space=Box((3 * self.rows * self.cols,)),
            perfect_information=True,
            max_game_length=self.rows * self.cols,
        )
        self.reset()

    def _num_actions(self) -> int:
        raise NotImplementedError

    def reset(self, seed: Optional[int] = None) -> None:
        self.board = np.full((self.rows, self.cols), -1, dtype=np.int8)
        self.player = 0
        self.winner: Optional[int] = None
        self.moves = 0
        self.history: list[int] = []

    def current_player(self) -> int:
        return TERMINAL if self.is_terminal() else self.player

    def is_terminal(self) -> bool:
        return self.winner is not None or self.moves == self.rows * self.cols

    def returns(self) -> np.ndarray:
        if self.winner is None:
            return np.zeros(2, dtype=np.float32)
        r = np.full(2, -1.0, dtype=np.float32)
        r[self.winner] = 1.0
        return r

    def observation(self, player: int) -> np.ndarray:
        """Planes: the observer's stones, the opponent's, and 'observer to move'."""
        obs = np.zeros((3, self.rows, self.cols), dtype=np.float32)
        obs[0] = self.board == player
        obs[1] = self.board == 1 - player
        obs[2] = float(self.player == player)
        return obs

    def state_observation(self) -> np.ndarray:
        return self.observation(0).reshape(-1)

    def clone(self) -> "BoardGame":
        g = object.__new__(type(self))
        g.__dict__.update(self.__dict__)
        g.board = self.board.copy()
        g.history = list(self.history)
        return g

    def determinize(self, player: int, rng: np.random.Generator) -> "BoardGame":
        return self.clone()  # perfect information

    def infostate_key(self, player: int) -> str:
        return f"{self.player}:" + ",".join(map(str, self.history))

    def observation_text(self, player: int) -> str:
        sym = {-1: ".", 0: "X", 1: "O"}
        rows = ["".join(sym[int(v)] for v in row) for row in self.board]
        return f"You are {'XO'[player]}.\n" + "\n".join(rows)

    def _check_win(self, r: int, c: int) -> bool:
        p = self.board[r, c]
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for sgn in (1, -1):
                rr, cc = r + sgn * dr, c + sgn * dc
                while 0 <= rr < self.rows and 0 <= cc < self.cols and self.board[rr, cc] == p:
                    n += 1
                    rr += sgn * dr
                    cc += sgn * dc
            if n >= self.win_length:
                return True
        return False
