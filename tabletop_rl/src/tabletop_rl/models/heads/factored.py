"""Factored policy head for flat-observation models.

A plain ``nn.Linear(hidden, total_actions)`` head gives every SWAP_PAIR
(own slot, opponent, opponent slot) its own output unit: S * (P-1) * S of them
(108 at 4 players x 6 slots), each trained only when that exact pair is taken
during a rare Jack or Queen power.

This head scores a pair as

    logit(i, o, j) = own_swap[i] + opp_swap[o, j] + <u[i], v[o, j]>

so a swap's logit is built from one per-own-slot score, one per-opponent-slot
score and a rank-``pair_rank`` interaction. That takes S + (P-1)*S units plus
``pair_rank`` * (S + (P-1)*S) for the interaction, instead of S * (P-1) * S.
Every pair shares the same per-slot scores, so experience on one swap moves
the others. The output is still one joint logit per flat action, so masking,
sampling, log-probs and the action layout are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from icecream import ActionLayout
from icecream_rl.models.base import assemble_flat_logits


class FactoredFlatHead(nn.Module):
    """Policy head mapping a context vector to flat action logits [B, A]."""

    def __init__(self, in_dim: int, layout: ActionLayout, pair_rank: int = 4) -> None:
        super().__init__()
        if pair_rank < 0:
            raise ValueError(f"pair_rank must be >= 0, got {pair_rank}")
        self.layout = layout
        self.pair_rank = pair_rank
        s, o = layout.max_slots, layout.num_players - 1
        self._s, self._o = s, o
        # Per own slot: REPLACE, PEEK_OWN, MATCH, swap score, then u (rank r).
        self._own_w = 4 + pair_rank
        # Per opponent slot: PEEK_OTHER, swap score, then v (rank r).
        self._opp_w = 2 + pair_rank
        out = 6 + s * self._own_w + o * s * self._opp_w
        self.proj = nn.Linear(in_dim, out)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b = h.shape[0]
        s, o, r = self._s, self._o, self.pair_rank
        z = self.proj(h)
        scalar = z[:, :6]
        own = z[:, 6 : 6 + s * self._own_w].reshape(b, s, self._own_w)
        opp = z[:, 6 + s * self._own_w :].reshape(b, o, s, self._opp_w)

        pair = own[:, :, 3, None, None] + opp[:, None, :, :, 1]  # [B, S, O, S]
        if r > 0:
            u = own[:, :, 4:]  # [B, S, r]
            v = opp[:, :, :, 2:]  # [B, O, S, r]
            pair = pair + torch.einsum("bir,bojr->bioj", u, v) / (r**0.5)

        return assemble_flat_logits(
            scalar, own[:, :, :3], opp[:, :, :, 0], pair, self.layout
        )


def build_flat_policy_head(
    kind: str, in_dim: int, layout: ActionLayout, pair_rank: int = 4
) -> nn.Module:
    """``"flat"``: one Linear unit per action. ``"factored"``: FactoredFlatHead."""
    kind = (kind or "flat").lower()
    if kind == "flat":
        return nn.Linear(in_dim, layout.total_actions)
    if kind == "factored":
        return FactoredFlatHead(in_dim, layout, pair_rank=pair_rank)
    raise ValueError(f"Unknown policy_head '{kind}'; expected 'flat' or 'factored'")
