"""Connect Four as batched tensors (see :mod:`tabletop_rl.core.tensor_game`), for search on the GPU.

The state is the same as :class:`~tabletop_games.connect_four.ConnectFour`'s: a 6x7 board of -1 (empty),
0 and 1, plus the column heights, so the two agree move for move. Wins are found with one small
convolution over the mover's stones (four 4x4 kernels: row, column and both diagonals)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from tabletop_rl.core.tensor_game import State, TensorGame

ROWS, COLS, WIN = 6, 7, 4


def _win_kernels() -> torch.Tensor:
    k = torch.zeros(4, 1, WIN, WIN)
    k[0, 0, 0, :] = 1  # row
    k[1, 0, :, 0] = 1  # column
    k[2, 0] = torch.eye(WIN)  # diagonal
    k[3, 0] = torch.eye(WIN).flip(1)  # anti-diagonal
    return k


class TensorConnectFour(TensorGame):
    num_actions = COLS
    obs_shape = (3, ROWS, COLS)

    def __init__(self) -> None:
        self._kernels: dict[torch.device, torch.Tensor] = {}
        self._zobrist: dict[torch.device, torch.Tensor] = {}

    def _k(self, device: torch.device) -> torch.Tensor:
        if device not in self._kernels:
            self._kernels[device] = _win_kernels().to(device)
        return self._kernels[device]

    def state_key(self, state):
        """A 64-bit Zobrist hash of the board (which also fixes the player to move), for evaluation caches."""
        dev = state["board"].device
        if dev not in self._zobrist:
            g = torch.Generator().manual_seed(4)
            self._zobrist[dev] = torch.randint(-2**62, 2**62, (2, ROWS * COLS), generator=g).to(dev)
        z = self._zobrist[dev]
        board = state["board"].flatten(1)
        return ((board == 0).long() * z[0]).sum(1) + ((board == 1).long() * z[1]).sum(1)  # wraps mod 2**64

    def init(self, batch, device):
        return {
            "board": torch.full((batch, ROWS, COLS), -1, dtype=torch.int8, device=device),
            "heights": torch.zeros(batch, COLS, dtype=torch.long, device=device),
            "player": torch.zeros(batch, dtype=torch.long, device=device),
            "winner": torch.full((batch,), -1, dtype=torch.long, device=device),
            "moves": torch.zeros(batch, dtype=torch.long, device=device),
        }

    def done(self, state):
        return (state["winner"] >= 0) | (state["moves"] >= ROWS * COLS)

    def current_player(self, state):
        return state["player"]

    def legal_mask(self, state):
        return (state["heights"] < ROWS) & ~self.done(state)[:, None]

    def observation(self, state):
        board, p = state["board"], state["player"].to(torch.int8)[:, None, None]
        b = board.shape[0]
        return torch.stack([(board == p).float(), (board == 1 - p).float(),
                            torch.ones(b, ROWS, COLS, device=board.device)], 1)

    def step(self, state, action):
        board, heights = state["board"].clone(), state["heights"].clone()
        player, winner, moves = state["player"], state["winner"], state["moves"]
        b = board.shape[0]
        ar = torch.arange(b, device=board.device)
        a = action.long().clamp(0, COLS - 1)
        h = heights[ar, a]
        live = ~self.done(state) & (h < ROWS)  # ended games, and full columns, change nothing
        row = (ROWS - 1 - h).clamp(0, ROWS - 1)
        cur = board[ar, row, a]
        board[ar, row, a] = torch.where(live, player.to(torch.int8), cur)
        heights[ar, a] = h + live.long()
        mine = (board == player.to(torch.int8)[:, None, None]).float().unsqueeze(1)
        mine = F.pad(mine, (0, WIN - 1, 0, WIN - 1))  # so every window start, up to the last row and column, fits
        won = live & (F.conv2d(mine, self._k(board.device)) >= WIN).flatten(1).any(1)
        new = {
            "board": board,
            "heights": heights,
            "player": torch.where(live, 1 - player, player),
            "winner": torch.where(won, player, winner),
            "moves": moves + live.long(),
        }
        return new, won.float(), self.done(new)

    def from_games(self, games: Sequence, device):
        import numpy as np

        board = torch.as_tensor(np.stack([g.board for g in games]), dtype=torch.int8, device=device)
        return {
            "board": board,
            "heights": (board != -1).sum(1).long(),
            "player": torch.as_tensor([g.player for g in games], dtype=torch.long, device=device),
            "winner": torch.as_tensor([-1 if g.winner is None else g.winner for g in games], dtype=torch.long,
                                      device=device),
            "moves": torch.as_tensor([g.moves for g in games], dtype=torch.long, device=device),
        }
