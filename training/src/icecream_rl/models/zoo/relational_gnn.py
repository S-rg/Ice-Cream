"""Relational Graph Neural Network policy architecture."""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from icecream import ActionLayout
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.models.encoders.gnn import RelationalGNNEncoder
from icecream_rl.models.heads.pointer import FactoredPointerHeads, make_mlp
from icecream_rl.models.registry import register_model
from icecream_rl.obs.privileged import PRIV_DIM
from icecream_rl.obs.tokens import TokensBatch


@register_model("relational_gnn")
class RelationalGNNPolicyNet(PolicyNet):
    """Relational Graph Neural Network policy with pointer heads and message passing."""

    obs_view = "tokens"
    dynamic_action_space = True

    def __init__(
        self,
        d_model: int = 128,
        d_rnn: int = 256,
        n_layers: int = 2,
        max_players: int = 4,
        max_slots: int = 6,
        n_slot_flags: int = 4,
        n_global_feats: int = 18,
        activation: str = "relu",
        dropout: float = 0.0,
        priv_dim: int = PRIV_DIM,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_rnn = d_rnn
        self.priv_dim = priv_dim
        self.layout = ActionLayout(max_players, max_slots)

        self.gnn = RelationalGNNEncoder(
            d_model=d_model,
            n_layers=n_layers,
            max_players=max_players,
            max_slots=max_slots,
            n_slot_flags=n_slot_flags,
            n_global_feats=n_global_feats,
            activation=activation,
        )

        self.gru = nn.GRUCell(d_model, d_rnn)

        self.heads = FactoredPointerHeads(
            slot_dim=d_model,
            ctx_dim=d_rnn,
            hidden_dim=128,
            activation=activation,
            dropout=dropout,
        )

        self.belief_head = nn.Linear(d_model, 13)
        self.value_head = make_mlp(
            d_rnn + priv_dim, 256, 1, activation=activation, dropout=dropout
        )

    def initial_state(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_rnn), dtype=torch.float32, device=device)

    def forward(
        self,
        obs: TokensBatch,
        state: Optional[torch.Tensor],
        mask: torch.Tensor,
        privileged: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        B, P, S = obs.slot_rank.shape
        device = obs.slot_rank.device

        if state is None:
            state = self.initial_state(B, device=device)

        # 1. GNN message passing over slots
        g_out, slot_h = self.gnn(obs)

        # 2. Recurrent update
        h = self.gru(g_out, state)
        ctx = h

        # 3. Factored pointer action heads
        layout = ActionLayout(P, S)
        logits = self.heads(slot_h, ctx, mask, layout)

        # 4. Belief head
        belief = self.belief_head(slot_h)

        # 5. Value head
        if privileged is None:
            privileged = torch.zeros((B, self.priv_dim), dtype=torch.float32, device=device)
        value = self.value_head(torch.cat([ctx, privileged], dim=-1)).squeeze(-1)

        return PolicyOutput(
            logits=logits,
            value=value,
            aux={"belief": belief},
            state=h,
        )

    def aux_losses(
        self, out: PolicyOutput, targets: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        losses = {}
        if "belief" in out.aux and "belief" in targets:
            pred = out.aux["belief"].view(-1, 13)
            tgt = targets["belief"].view(-1)
            losses["belief"] = F.cross_entropy(pred, tgt, ignore_index=-100)
        return losses
