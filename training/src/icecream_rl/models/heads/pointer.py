"""Factored pointer action heads with configurable activations and dropout."""

from __future__ import annotations

import torch
import torch.nn as nn
from icecream import ActionLayout
from icecream_rl.models.base import assemble_flat_logits


def make_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    activation: str = "relu",
    dropout: float = 0.0,
) -> nn.Sequential:
    act_cls = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "tanh": nn.Tanh,
    }.get(activation.lower(), nn.ReLU)

    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        act_cls(),
    ]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class FactoredPointerHeads(nn.Module):
    """Pointer-style action heads scoring actions from target slot embeddings."""

    def __init__(
        self,
        slot_dim: int = 128,
        ctx_dim: int = 256,
        hidden_dim: int = 128,
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.scalar_head = make_mlp(
            ctx_dim, hidden_dim, 6, activation=activation, dropout=dropout
        )
        self.own_head = make_mlp(
            slot_dim + ctx_dim, hidden_dim, 3, activation=activation, dropout=dropout
        )
        self.opp_head = make_mlp(
            slot_dim + ctx_dim, hidden_dim, 1, activation=activation, dropout=dropout
        )
        self.pair_head = make_mlp(
            2 * slot_dim + ctx_dim, hidden_dim, 1, activation=activation, dropout=dropout
        )

    def forward(
        self,
        slot_h: torch.Tensor,  # [B, P, S, d]
        ctx: torch.Tensor,  # [B, ctx_dim]
        mask: torch.Tensor,  # [B, A]
        layout: ActionLayout,
    ) -> torch.Tensor:
        B, P, S, d = slot_h.shape
        me = slot_h[:, 0]  # [B, S, d]
        opp = slot_h[:, 1:]  # [B, P-1, S, d]
        P_minus_1 = opp.shape[1]

        # 1. Scalar actions
        scalar_logits = self.scalar_head(ctx)  # [B, 6]

        # 2. Own-slot actions
        own_feat = torch.cat([me, ctx.unsqueeze(1).expand(-1, S, -1)], dim=-1)
        own_logits = self.own_head(own_feat)  # [B, S, 3]

        # 3. Opp-slot actions
        opp_feat = torch.cat(
            [opp, ctx.unsqueeze(1).unsqueeze(2).expand(-1, P_minus_1, S, -1)], dim=-1
        )
        opp_logits = self.opp_head(opp_feat).squeeze(-1)  # [B, P-1, S]

        # 4. Pair-slot actions
        me_exp = me[:, :, None, None, :].expand(-1, -1, P_minus_1, S, -1)
        opp_exp = opp[:, None, :, :, :].expand(-1, S, -1, -1, -1)
        ctx_exp = ctx[:, None, None, None, :].expand(-1, S, P_minus_1, S, -1)
        pair_feat = torch.cat([me_exp, opp_exp, ctx_exp], dim=-1)
        pair_logits = self.pair_head(pair_feat).squeeze(-1)  # [B, S, P-1, S]

        logits = assemble_flat_logits(
            scalar_logits, own_logits, opp_logits, pair_logits, layout
        )
        logits = logits.masked_fill(~mask, -1e9)
        return logits
