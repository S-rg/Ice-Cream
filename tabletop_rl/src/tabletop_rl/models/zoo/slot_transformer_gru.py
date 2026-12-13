"""Slot-Transformer GRU reference model (section 5)."""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from icecream import ActionLayout, N_PHASES
from icecream_rl.models.base import PolicyNet, PolicyOutput, assemble_flat_logits
from icecream_rl.models.registry import register_model
from icecream_rl.obs.privileged import PRIV_DIM
from icecream_rl.obs.tokens import TokensBatch


def mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


@register_model("slot_transformer_gru")
class SlotTransformerGRU(PolicyNet):
    """Reference neural architecture combining set-reasoning slot transformer with GRU memory."""

    obs_view = "tokens"
    dynamic_action_space = True

    def __init__(
        self,
        d_model: int = 128,
        d_rnn: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        max_players: int = 4,
        max_slots: int = 6,
        n_slot_flags: int = 4,
        n_global_feats: int = 18,
        priv_dim: int = PRIV_DIM,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_rnn = d_rnn
        self.max_players = max_players
        self.max_slots = max_slots
        self.priv_dim = priv_dim
        self.layout = ActionLayout(max_players, max_slots)

        # Embeddings
        self.rank_emb = nn.Embedding(15, d_model)  # 13 ranks + UNKNOWN + EMPTY
        self.owner_emb = nn.Embedding(max_players, d_model)
        self.slot_emb = nn.Embedding(max_slots, d_model)
        self.flag_proj = nn.Linear(n_slot_flags, d_model)

        self.phase_emb = nn.Embedding(N_PHASES, d_model)
        self.glob_proj = nn.Linear(n_global_feats, d_model)

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Recurrent cell
        self.gru = nn.GRUCell(d_model, d_rnn)

        # Heads
        self.scalar_head = mlp(d_rnn, 128, 6)  # DRAW, STOP, DISCARD, Q_SWAP, Q_KEEP, PASS
        self.own_head = mlp(d_model + d_rnn, 128, 3)  # REPLACE, PEEK_OWN, MATCH
        self.opp_head = mlp(d_model + d_rnn, 128, 1)  # PEEK_OTHER
        self.pair_head = mlp(2 * d_model + d_rnn, 128, 1)  # SWAP_PAIR

        self.belief_head = nn.Linear(d_model, 13)
        self.value_head = mlp(d_rnn + priv_dim, 256, 1)

    def initial_state(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_rnn), dtype=torch.float32, device=device)

    def encoder_step(self, obs: TokensBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode tokens -> (global summary [B, d], slot features [B, P, S, d])."""
        B, P, S = obs.slot_rank.shape

        # 1. Slot tokens: [B, P*S, d]
        slot_tok = (
            self.rank_emb(obs.slot_rank)
            + self.owner_emb(obs.owner_idx)
            + self.slot_emb(obs.slot_idx)
            + self.flag_proj(obs.slot_flags)
        )
        slot_tok = slot_tok.view(B, P * S, -1)

        # 2. Global token: [B, 1, d]
        # Drawn and discard_top use rank_emb (up to 14 classes, clamp to 14)
        drawn_clamped = torch.clamp(obs.drawn, 0, 14)
        discard_clamped = torch.clamp(obs.discard_top, 0, 14)
        g = (
            self.glob_proj(obs.glob)
            + self.phase_emb(obs.phase)
            + self.rank_emb(drawn_clamped)
            + self.rank_emb(discard_clamped)
        ).unsqueeze(1)

        # Transformer over [g, slot_tokens]
        seq = torch.cat([g, slot_tok], dim=1)
        pad_mask = obs.pad_mask
        if pad_mask.shape[1] != seq.shape[1]:
            pad_mask = pad_mask[:, : seq.shape[1]]

        enc_out = self.encoder(seq, src_key_padding_mask=pad_mask)
        return enc_out[:, 0], enc_out[:, 1:].view(B, P, S, -1)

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

        g_out, slot_h = self.encoder_step(obs)

        # 3. Recurrent update
        h = self.gru(g_out, state)
        ctx = h

        # 4. Heads
        me = slot_h[:, 0]  # [B, S, d]
        opp = slot_h[:, 1:]  # [B, P-1, S, d]
        P_minus_1 = opp.shape[1]

        # Scalar head
        scalar_logits = self.scalar_head(ctx)  # [B, 6]

        # Own-slot head
        own_feat = torch.cat([me, ctx.unsqueeze(1).expand(-1, S, -1)], dim=-1)
        own_logits = self.own_head(own_feat)  # [B, S, 3]

        # Opp-slot head
        opp_feat = torch.cat(
            [opp, ctx.unsqueeze(1).unsqueeze(2).expand(-1, P_minus_1, S, -1)], dim=-1
        )
        opp_logits = self.opp_head(opp_feat).squeeze(-1)  # [B, P-1, S]

        # Pair head: [B, S, P-1, S, 2*d + r]
        me_exp = me[:, :, None, None, :].expand(-1, -1, P_minus_1, S, -1)
        opp_exp = opp[:, None, :, :, :].expand(-1, S, -1, -1, -1)
        ctx_exp = ctx[:, None, None, None, :].expand(-1, S, P_minus_1, S, -1)
        pair_feat = torch.cat([me_exp, opp_exp, ctx_exp], dim=-1)
        pair_logits = self.pair_head(pair_feat).squeeze(-1)  # [B, S, P-1, S]

        layout = ActionLayout(P, S)
        logits = assemble_flat_logits(
            scalar_logits, own_logits, opp_logits, pair_logits, layout
        )

        # Mask invalid actions
        logits = logits.masked_fill(~mask, -1e9)

        # Belief head
        belief = self.belief_head(slot_h)  # [B, P, S, 13]

        # Value head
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
