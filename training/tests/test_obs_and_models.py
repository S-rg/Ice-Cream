"""Tests for observation views, neural models, and checkpointing."""

from __future__ import annotations

import os
import tempfile
import numpy as np
import pytest
import torch

from icecream import ActionLayout, Game, RuleConfig
from icecream_rl.models.base import assemble_flat_logits
from icecream_rl.models.zoo.flat_models import FlatMLPPolicyNet, GRUFlatPolicyNet
from icecream_rl.models.zoo.slot_transformer_gru import SlotTransformerGRU
from icecream_rl.obs.flat import FLAT_OBS_DIM, view_flat
from icecream_rl.obs.privileged import PRIV_DIM, encode_privileged_state, extract_belief_targets, view_privileged
from icecream_rl.obs.text import view_text
from icecream_rl.obs.tokens import TokensBatch, view_tokens


def test_obs_views():
    game = Game(RuleConfig(num_players=2, max_slots=4))
    game.reset(42)
    info = game.infoset(0)

    # 1. Flat view
    flat = view_flat(info)
    assert isinstance(flat, np.ndarray)
    assert flat.shape == (FLAT_OBS_DIM,)

    # Batched flat view
    flat_batch = view_flat([info, info])
    assert flat_batch.shape == (2, FLAT_OBS_DIM)

    # 2. Token view
    tok = view_tokens(info)
    assert isinstance(tok, TokensBatch)
    assert tok.slot_rank.shape == (1, 2, 4)
    assert tok.owner_idx.shape == (1, 2, 4)
    assert tok.slot_idx.shape == (1, 2, 4)
    assert tok.glob.shape == (1, 18)

    # Batched token view
    tok_batch = view_tokens([info, info])
    assert tok_batch.slot_rank.shape == (2, 2, 4)

    # 3. Text view
    text = view_text(info)
    assert isinstance(text, str)
    assert "Game State" in text

    # 4. Privileged view
    priv = view_privileged(game)
    assert isinstance(priv, np.ndarray)
    assert priv.shape == (PRIV_DIM,)


def test_slot_transformer_forward_and_loss():
    model = SlotTransformerGRU(d_model=64, d_rnn=128, n_heads=2, n_layers=1, max_players=2, max_slots=4)
    game = Game(RuleConfig(num_players=2, max_slots=4))
    game.reset(1)
    info = game.infoset(0)

    tok_batch = view_tokens([info, info])
    mask = torch.ones((2, 38), dtype=torch.bool)
    mask[:, 0] = False  # Action 0 masked out

    out = model(tok_batch, state=None, mask=mask)
    assert out.logits.shape == (2, 38)
    assert out.logits[0, 0].item() < -1e8  # Masked action logit should be very negative
    assert out.value.shape == (2,)
    assert out.state.shape == (2, 128)
    assert "belief" in out.aux
    assert out.aux["belief"].shape == (2, 2, 4, 13)

    # Test aux loss
    targets = {"belief": torch.zeros((2, 2, 4), dtype=torch.int64)}
    losses = model.aux_losses(out, targets)
    assert "belief" in losses
    assert losses["belief"].item() > 0.0


def test_flat_models_forward():
    mlp = FlatMLPPolicyNet(in_dim=FLAT_OBS_DIM, hidden_dim=64, num_players=2, max_slots=4)
    gru = GRUFlatPolicyNet(in_dim=FLAT_OBS_DIM, hidden_dim=64, num_players=2, max_slots=4)

    obs = torch.zeros((2, FLAT_OBS_DIM), dtype=torch.float32)
    mask = torch.ones((2, 38), dtype=torch.bool)

    out_mlp = mlp(obs, state=None, mask=mask)
    assert out_mlp.logits.shape == (2, 38)
    assert out_mlp.value.shape == (2,)

    h_gru = gru.initial_state(2)
    out_gru = gru(obs, state=h_gru, mask=mask)
    assert out_gru.logits.shape == (2, 38)
    assert out_gru.state.shape == (2, 64)
