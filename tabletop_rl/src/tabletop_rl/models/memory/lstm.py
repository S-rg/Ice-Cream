"""LSTM recurrent memory module with seamless packed tensor interface."""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn


class LSTMMemory(nn.Module):
    """LSTM cell maintaining hidden and cell states in a single packed tensor [B, 2*hidden_dim]."""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.cell = nn.LSTMCell(in_dim, hidden_dim)

    def initial_state(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        """Returns packed initial zeros [B, 2 * hidden_dim]."""
        return torch.zeros(
            (batch_size, 2 * self.hidden_dim), dtype=torch.float32, device=device
        )

    def forward(
        self, x: torch.Tensor, packed_state: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns:

        - h: current hidden output [B, hidden_dim]
        - next_packed: updated packed state [B, 2 * hidden_dim]
        """
        B = x.shape[0]
        device = x.device
        if packed_state is None or packed_state.shape[0] != B:
            packed_state = self.initial_state(B, device=device)

        h_prev = packed_state[:, : self.hidden_dim]
        c_prev = packed_state[:, self.hidden_dim :]

        h_next, c_next = self.cell(x, (h_prev, c_prev))
        next_packed = torch.cat([h_next, c_next], dim=-1)

        return h_next, next_packed
