"""Recurrent memory between a player's decisions: ``none``, ``gru`` or ``lstm``.

State is one tensor ``[B, state_dim]`` (the LSTM packs ``h`` and ``c``), so
rollouts can store it per decision.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from tabletop_rl.nn.registry import MEMORIES, lookup, register_memory


class Memory(nn.Module):
    out_dim: int = 0
    state_dim: int = 0

    def initial_state(self, batch_size: int, device: Any = "cpu") -> Optional[torch.Tensor]:
        if not self.state_dim:
            return None
        return torch.zeros((batch_size, self.state_dim), dtype=torch.float32, device=device)

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor]) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError


def build_memory(in_dim: int, cfg: Mapping[str, Any] | None) -> Memory:
    cfg = dict(cfg or {})
    t = cfg.pop("type", "none").lower()
    return lookup(MEMORIES, "memory", t)(in_dim, **cfg)


@register_memory("none")
class NoMemory(Memory):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.out_dim = in_dim

    def forward(self, x, state):
        return x, None


@register_memory("gru")
class GRUMemory(Memory):
    def __init__(self, in_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.cell = nn.GRUCell(in_dim, hidden)
        self.out_dim = self.state_dim = hidden

    def forward(self, x, state):
        if state is None or state.shape[0] != x.shape[0]:
            state = self.initial_state(x.shape[0], x.device)
        h = self.cell(x, state)
        return h, h


@register_memory("lstm")
class LSTMMemory(Memory):
    def __init__(self, in_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.cell = nn.LSTMCell(in_dim, hidden)
        self.out_dim = hidden
        self.state_dim = 2 * hidden

    def forward(self, x, state):
        if state is None or state.shape[0] != x.shape[0]:
            state = self.initial_state(x.shape[0], x.device)
        h, c = self.cell(x, (state[:, : self.hidden], state[:, self.hidden:]))
        return h, torch.cat([h, c], -1)


__all__ = ["Memory", "build_memory", "NoMemory", "GRUMemory", "LSTMMemory"]
