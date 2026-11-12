"""Base neural network interfaces and policy output dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar, Optional
import torch
import torch.nn as nn

from icecream import ActionLayout


@dataclass
class PolicyOutput:
    """Standardized output produced by all PolicyNet models."""

    logits: torch.Tensor  # [B, total_actions]
    value: Optional[torch.Tensor] = None  # [B]
    aux: dict[str, torch.Tensor] = field(default_factory=dict)  # e.g. {"belief": [B, P, S, 13]}
    state: Optional[torch.Tensor] = None  # recurrent hidden state [B, hidden_dim]


class PolicyNet(nn.Module, ABC):
    """Abstract base class for all neural policy models."""

    obs_view: ClassVar[str] = "flat"
    # True for models whose logits are sized from each observation (pointer
    # heads over token slots). Their ``layout`` is a capacity limit, not the
    # width of the action space, so a 4x6 model can play a 2x4 game.
    dynamic_action_space: ClassVar[bool] = False

    @abstractmethod
    def initial_state(self, batch_size: int, device: torch.device | str = "cpu") -> Optional[torch.Tensor]:
        """Return initial recurrent hidden state, or None if feed-forward."""
        ...

    @abstractmethod
    def forward(
        self,
        obs: Any,
        state: Optional[torch.Tensor],
        mask: torch.Tensor,
        privileged: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        """Forward pass computing action logits, value estimate, and auxiliary outputs."""
        ...

    def aux_losses(
        self, out: PolicyOutput, targets: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Compute optional auxiliary losses (e.g. belief prediction cross-entropy)."""
        return {}


def assemble_flat_logits(
    scalar: torch.Tensor,  # [B, 6]: DRAW, STOP, DISCARD, Q_SWAP, Q_KEEP, PASS
    own: torch.Tensor,  # [B, S, 3]: REPLACE, PEEK_OWN, MATCH
    opp: torch.Tensor,  # [B, P-1, S]: PEEK_OTHER
    pair: torch.Tensor,  # [B, S, P-1, S]: SWAP_PAIR
    layout: ActionLayout,
) -> torch.Tensor:
    """Scatter factored action head logits into flat action space [B, A]."""
    B = scalar.shape[0]
    A = layout.total_actions
    device = scalar.device
    logits = torch.zeros((B, A), dtype=torch.float32, device=device)

    # 1. Scalar actions
    logits[:, layout.draw_off] = scalar[:, 0]
    logits[:, layout.stop_off] = scalar[:, 1]
    logits[:, layout.discard_off] = scalar[:, 2]
    logits[:, layout.q_decide_off] = scalar[:, 3]  # Q_SWAP
    logits[:, layout.q_decide_off + 1] = scalar[:, 4]  # Q_KEEP
    logits[:, layout.pass_off] = scalar[:, 5]

    # 2. Own-slot actions
    s_dim = own.shape[1]
    # REPLACE
    logits[:, layout.replace_off : layout.replace_off + s_dim] = own[:, :, 0]
    # PEEK_OWN
    logits[:, layout.peek_own_off : layout.peek_own_off + s_dim] = own[:, :, 1]
    # MATCH
    logits[:, layout.match_off : layout.match_off + s_dim] = own[:, :, 2]

    # 3. Opp-slot actions: PEEK_OTHER
    # opp has shape [B, P-1, S]
    opp_flat = opp.reshape(B, -1)
    n_opp_slots = opp_flat.shape[1]
    logits[:, layout.peek_other_off : layout.peek_other_off + n_opp_slots] = opp_flat

    # 4. Pair actions: SWAP_PAIR
    # pair has shape [B, S, P-1, S]
    pair_flat = pair.reshape(B, -1)
    n_pair = pair_flat.shape[1]
    logits[:, layout.swap_pair_off : layout.swap_pair_off + n_pair] = pair_flat

    return logits
