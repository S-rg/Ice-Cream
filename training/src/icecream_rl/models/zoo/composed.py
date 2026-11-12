"""Composed modular policy network assembling interchangeable encoder, memory, and head parts."""

from __future__ import annotations

from typing import Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from icecream import ActionLayout
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.models.encoders.deepsets import DeepSetsEncoder
from icecream_rl.models.encoders.gnn import RelationalGNNEncoder
from icecream_rl.models.heads.factored import FactoredFlatHead
from icecream_rl.models.heads.pointer import FactoredPointerHeads, make_mlp
from icecream_rl.models.memory.lstm import LSTMMemory
from icecream_rl.models.registry import register_model
from icecream_rl.models.zoo.slot_transformer_gru import SlotTransformerGRU
from icecream_rl.obs.flat import FLAT_OBS_DIM
from icecream_rl.obs.privileged import PRIV_DIM
from icecream_rl.obs.tokens import TokensBatch


@register_model("composed")
class ComposedPolicyNet(PolicyNet):
    """Modular network assembling pluggable encoder, memory, and heads from configuration."""

    def __init__(
        self,
        encoder: dict[str, Any] | None = None,
        memory: dict[str, Any] | None = None,
        heads: dict[str, Any] | None = None,
        num_players: int = 2,
        max_slots: int = 4,
        priv_dim: int = PRIV_DIM,
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_players = num_players
        self.max_slots = max_slots
        self.priv_dim = priv_dim
        self.layout = ActionLayout(num_players, max_slots)

        encoder_cfg = encoder or {"type": "slot_transformer", "d_model": 128}
        memory_cfg = memory or {"type": "gru", "hidden": 256}
        heads_cfg = heads or {"policy": "pointer", "value": "privileged", "aux": ["belief"]}

        enc_type = encoder_cfg.get("type", "slot_transformer").lower()
        d_model = encoder_cfg.get("d_model", encoder_cfg.get("width", 128))
        self.enc_type = enc_type

        # Configure encoder and obs_view
        if enc_type == "flat_mlp":
            self.obs_view = "flat"
            self.encoder_module = nn.Sequential(
                nn.Linear(FLAT_OBS_DIM, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
            )
        elif enc_type == "deepsets":
            self.obs_view = "tokens"
            self.encoder_module = DeepSetsEncoder(
                d_model=d_model,
                max_players=num_players,
                max_slots=max_slots,
                activation=activation,
            )
        elif enc_type == "gnn":
            self.obs_view = "tokens"
            self.encoder_module = RelationalGNNEncoder(
                d_model=d_model,
                max_players=num_players,
                max_slots=max_slots,
                activation=activation,
            )
        else:  # slot_transformer default
            self.obs_view = "tokens"
            self.encoder_module = SlotTransformerGRU(
                d_model=d_model,
                max_players=num_players,
                max_slots=max_slots,
            )

        # Configure memory
        mem_type = memory_cfg.get("type", "gru").lower()
        hidden_dim = memory_cfg.get("hidden", 256)
        self.mem_type = mem_type
        self.hidden_dim = hidden_dim

        if mem_type == "gru":
            self.memory_module = nn.GRUCell(d_model, hidden_dim)
        elif mem_type == "lstm":
            self.memory_module = LSTMMemory(d_model, hidden_dim)
        else:
            self.memory_module = None
            hidden_dim = d_model

        # Configure heads
        policy_head_type = heads_cfg.get("policy", "pointer").lower()
        self.policy_head_type = policy_head_type

        if policy_head_type == "pointer" and self.obs_view == "tokens":
            self.policy_head = FactoredPointerHeads(
                slot_dim=d_model,
                ctx_dim=hidden_dim,
                hidden_dim=128,
                activation=activation,
                dropout=dropout,
            )
        elif policy_head_type == "factored":
            self.policy_head = FactoredFlatHead(
                hidden_dim, self.layout, pair_rank=int(heads_cfg.get("pair_rank", 4))
            )
        else:
            self.policy_head = nn.Linear(hidden_dim, self.layout.total_actions)

        # Value head: privileged or local
        val_type = heads_cfg.get("value", "privileged").lower()
        val_in_dim = hidden_dim + (priv_dim if val_type == "privileged" else 0)
        self.val_type = val_type
        self.value_head = make_mlp(
            val_in_dim, 256, 1, activation=activation, dropout=dropout
        )

        # Auxiliary heads
        self.aux_heads = heads_cfg.get("aux", ["belief"])
        if "belief" in self.aux_heads and self.obs_view == "tokens":
            self.belief_head = nn.Linear(d_model, 13)
        else:
            self.belief_head = None

    def initial_state(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> Optional[torch.Tensor]:
        if self.mem_type == "gru":
            return torch.zeros(
                (batch_size, self.hidden_dim), dtype=torch.float32, device=device
            )
        elif self.mem_type == "lstm":
            return self.memory_module.initial_state(batch_size, device=device)
        return None

    def forward(
        self,
        obs: Any,
        state: Optional[torch.Tensor],
        mask: torch.Tensor,
        privileged: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        # 1. Encode
        slot_h = None
        if self.enc_type == "flat_mlp":
            if not isinstance(obs, torch.Tensor):
                obs = torch.from_numpy(obs).float()
            device = obs.device
            B = obs.shape[0]
            g_out = self.encoder_module(obs)
        elif self.enc_type in ("deepsets", "gnn"):
            device = obs.slot_rank.device
            B, P, S = obs.slot_rank.shape
            g_out, slot_h = self.encoder_module(obs)
        else:
            # Reusing slot_transformer encoder
            device = obs.slot_rank.device
            B, P, S = obs.slot_rank.shape
            g_out, slot_h = self.encoder_module.encoder_step(obs)

        # 2. Recurrent memory
        if self.mem_type == "gru":
            if state is None or state.shape[0] != B:
                state = self.initial_state(B, device=device)
            next_state = self.memory_module(g_out, state)
            ctx = next_state
        elif self.mem_type == "lstm":
            ctx, next_state = self.memory_module(g_out, state)
        else:
            ctx = g_out
            next_state = None

        # 3. Policy logits
        if isinstance(self.policy_head, FactoredPointerHeads) and slot_h is not None:
            layout = ActionLayout(P, S)
            logits = self.policy_head(slot_h, ctx, mask, layout)
        else:
            logits = self.policy_head(ctx)
            logits = logits.masked_fill(~mask, -1e9)

        # 4. Value
        if self.val_type == "privileged":
            if privileged is None:
                privileged = torch.zeros((B, self.priv_dim), dtype=torch.float32, device=device)
            elif not isinstance(privileged, torch.Tensor):
                privileged = torch.from_numpy(privileged).float().to(device)
            val_in = torch.cat([ctx, privileged], dim=-1)
        else:
            val_in = ctx
        value = self.value_head(val_in).squeeze(-1)

        # 5. Auxiliary
        aux = {}
        if self.belief_head is not None and slot_h is not None:
            aux["belief"] = self.belief_head(slot_h)

        return PolicyOutput(logits=logits, value=value, aux=aux, state=next_state)

    def aux_losses(
        self, out: PolicyOutput, targets: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        losses = {}
        if "belief" in out.aux and "belief" in targets:
            pred = out.aux["belief"].view(-1, 13)
            tgt = targets["belief"].view(-1)
            losses["belief"] = F.cross_entropy(pred, tgt, ignore_index=-100)
        return losses
