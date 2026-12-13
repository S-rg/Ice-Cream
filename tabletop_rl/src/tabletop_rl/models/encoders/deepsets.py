"""DeepSets permutation-invariant set encoder for card slots."""

from __future__ import annotations

import torch
import torch.nn as nn
from icecream import N_PHASES
from icecream_rl.obs.tokens import TokensBatch


class DeepSetsEncoder(nn.Module):
    """DeepSets encoder applying permutation-invariant pooling over card slots."""

    def __init__(
        self,
        d_model: int = 128,
        max_players: int = 4,
        max_slots: int = 6,
        n_slot_flags: int = 4,
        n_global_feats: int = 18,
        pooling: str = "mean",  # 'mean', 'sum', 'max'
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_players = max_players
        self.max_slots = max_slots
        self.pooling = pooling

        act_cls = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "tanh": nn.Tanh,
        }.get(activation.lower(), nn.ReLU)

        # Slot embeddings
        self.rank_emb = nn.Embedding(15, d_model)
        self.owner_emb = nn.Embedding(max_players, d_model)
        self.slot_emb = nn.Embedding(max_slots, d_model)
        self.flag_proj = nn.Linear(n_slot_flags, d_model)

        # Phi network: element-wise feature extractor
        self.phi = nn.Sequential(
            nn.Linear(d_model, d_model),
            act_cls(),
            nn.Linear(d_model, d_model),
        )

        # Global projections
        self.phase_emb = nn.Embedding(N_PHASES, d_model)
        self.glob_proj = nn.Linear(n_global_feats, d_model)

        # Rho network: post-pooling hand transformer
        self.rho = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            act_cls(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self, obs: TokensBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns:

        - g_out: global context embedding [B, d_model]
        - slot_h: per-slot embeddings [B, P, S, d_model]
        """
        B, P, S = obs.slot_rank.shape

        # Slot representations
        slot_raw = (
            self.rank_emb(obs.slot_rank)
            + self.owner_emb(obs.owner_idx)
            + self.slot_emb(obs.slot_idx)
            + self.flag_proj(obs.slot_flags)
        )
        slot_h = self.phi(slot_raw)  # [B, P, S, d]

        # Invariant pooling over slots within each player's hand
        if self.pooling == "sum":
            pooled_hand = torch.sum(slot_h, dim=2)  # [B, P, d]
        elif self.pooling == "max":
            pooled_hand = torch.max(slot_h, dim=2).values
        else:
            pooled_hand = torch.mean(slot_h, dim=2)

        # Global features
        drawn_clamped = torch.clamp(obs.drawn, 0, 14)
        discard_clamped = torch.clamp(obs.discard_top, 0, 14)
        g_raw = (
            self.glob_proj(obs.glob)
            + self.phase_emb(obs.phase)
            + self.rank_emb(drawn_clamped)
            + self.rank_emb(discard_clamped)
        )  # [B, d]

        # Overall pool across all players' hands
        all_hands_pool = torch.mean(pooled_hand, dim=1)  # [B, d]

        # Combine global and set pool through rho
        g_out = self.rho(torch.cat([g_raw, all_hands_pool], dim=-1))  # [B, d]

        return g_out, slot_h
