"""Relational Graph Neural Network encoder for card game representations."""

from __future__ import annotations

import torch
import torch.nn as nn
from icecream import N_PHASES
from icecream_rl.obs.tokens import TokensBatch


class RelationalGNNEncoder(nn.Module):
    """Message passing GNN modeling intra-hand and inter-player card relations."""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 2,
        max_players: int = 4,
        max_slots: int = 6,
        n_slot_flags: int = 4,
        n_global_feats: int = 18,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_players = max_players
        self.max_slots = max_slots

        act_cls = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "tanh": nn.Tanh,
        }.get(activation.lower(), nn.ReLU)

        # Node embeddings
        self.rank_emb = nn.Embedding(15, d_model)
        self.owner_emb = nn.Embedding(max_players, d_model)
        self.slot_emb = nn.Embedding(max_slots, d_model)
        self.flag_proj = nn.Linear(n_slot_flags, d_model)

        # Edge type embeddings: 0=intra-hand, 1=inter-player
        self.edge_emb = nn.Embedding(2, d_model)

        # Global projections
        self.phase_emb = nn.Embedding(N_PHASES, d_model)
        self.glob_proj = nn.Linear(n_global_feats, d_model)

        # Message passing layers
        self.msg_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3 * d_model, d_model),
                act_cls(),
                nn.Linear(d_model, d_model),
            )
            for _ in range(n_layers)
        ])
        self.update_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                act_cls(),
                nn.Linear(d_model, d_model),
            )
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

        self.readout = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            act_cls(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self, obs: TokensBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, P, S = obs.slot_rank.shape
        N_nodes = P * S
        device = obs.slot_rank.device

        # Initial node features [B, N_nodes, d]
        h = (
            self.rank_emb(obs.slot_rank)
            + self.owner_emb(obs.owner_idx)
            + self.slot_emb(obs.slot_idx)
            + self.flag_proj(obs.slot_flags)
        ).view(B, N_nodes, self.d_model)

        # Construct edge types matrix [N_nodes, N_nodes]
        # Same owner -> edge type 0, different owner -> edge type 1
        owners = obs.owner_idx[0].view(-1)  # [N_nodes]
        same_owner = (owners.unsqueeze(0) == owners.unsqueeze(1)).long()  # 1 if same, 0 if diff
        edge_types = 1 - same_owner  # 0 if same, 1 if diff
        edge_feats = self.edge_emb(edge_types).unsqueeze(0).expand(B, -1, -1, -1)  # [B, N, N, d]

        # Message passing
        for layer_idx in range(self.n_layers):
            msg_net = self.msg_nets[layer_idx]
            upd_net = self.update_nets[layer_idx]
            norm = self.norms[layer_idx]

            # Pairwise features [B, N, N, 3*d]
            h_i = h.unsqueeze(2).expand(-1, -1, N_nodes, -1)
            h_j = h.unsqueeze(1).expand(-1, N_nodes, -1, -1)
            pair = torch.cat([h_i, h_j, edge_feats], dim=-1)

            # Messages [B, N, N, d]
            messages = msg_net(pair)
            agg_msg = torch.mean(messages, dim=2)  # Aggregate across incoming edges: [B, N, d]

            # Update nodes
            new_h = upd_net(torch.cat([h, agg_msg], dim=-1))
            h = norm(h + new_h)

        slot_h = h.view(B, P, S, self.d_model)

        # Global features
        drawn_clamped = torch.clamp(obs.drawn, 0, 14)
        discard_clamped = torch.clamp(obs.discard_top, 0, 14)
        g_raw = (
            self.glob_proj(obs.glob)
            + self.phase_emb(obs.phase)
            + self.rank_emb(drawn_clamped)
            + self.rank_emb(discard_clamped)
        )

        graph_pool = torch.mean(h, dim=1)  # [B, d]
        g_out = self.readout(torch.cat([g_raw, graph_pool], dim=-1))

        return g_out, slot_h
