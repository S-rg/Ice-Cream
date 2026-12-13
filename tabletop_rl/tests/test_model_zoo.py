"""Unit and contract tests for the expanded neural model zoo and hparam configurations."""

from __future__ import annotations

import torch
import pytest

from icecream import ActionLayout, Game, RuleConfig
from icecream_rl.models.zoo.composed import ComposedPolicyNet
from icecream_rl.models.zoo.deepsets_gru import DeepSetsGRU
from icecream_rl.models.zoo.lstm_flat import LSTMFlatPolicyNet
from icecream_rl.models.zoo.relational_gnn import RelationalGNNPolicyNet
from icecream_rl.algos.ppo import PPOTrainer
from icecream_rl.obs.flat import FLAT_OBS_DIM, view_flat
from icecream_rl.obs.tokens import view_tokens


def test_deepsets_gru_forward_and_recurrent_state():
    model = DeepSetsGRU(d_model=32, d_rnn=64, max_players=2, max_slots=4)
    game = Game(RuleConfig(num_players=2, max_slots=4))
    game.reset(10)
    info = game.infoset(0)

    tok_batch = view_tokens([info, info])
    mask = torch.ones((2, 38), dtype=torch.bool)
    mask[:, 0] = False  # Mask action 0

    init_h = model.initial_state(2)
    out = model(tok_batch, state=init_h, mask=mask)

    assert out.logits.shape == (2, 38)
    assert out.logits[0, 0].item() < -1e8
    assert out.state.shape == (2, 64)
    assert out.value.shape == (2,)
    assert "belief" in out.aux
    assert out.aux["belief"].shape == (2, 2, 4, 13)


def test_lstm_flat_forward_and_packed_state():
    model = LSTMFlatPolicyNet(in_dim=FLAT_OBS_DIM, hidden_dim=64, num_players=2, max_slots=4)
    obs = torch.zeros((2, FLAT_OBS_DIM), dtype=torch.float32)
    mask = torch.ones((2, 38), dtype=torch.bool)

    # Packed LSTM state is [B, 2*hidden_dim]
    init_state = model.initial_state(2)
    assert init_state.shape == (2, 128)

    out = model(obs, state=init_state, mask=mask)
    assert out.logits.shape == (2, 38)
    assert out.state.shape == (2, 128)
    assert out.value.shape == (2,)


def test_relational_gnn_forward():
    model = RelationalGNNPolicyNet(
        d_model=32, d_rnn=64, n_layers=2, max_players=2, max_slots=4
    )
    game = Game(RuleConfig(num_players=2, max_slots=4))
    game.reset(20)
    info = game.infoset(0)

    tok_batch = view_tokens([info, info])
    mask = torch.ones((2, 38), dtype=torch.bool)

    out = model(tok_batch, state=None, mask=mask)
    assert out.logits.shape == (2, 38)
    assert out.state.shape == (2, 64)
    assert out.value.shape == (2,)


def test_composed_policy_net_variants():
    # 1. Composed: flat_mlp + lstm + flat head
    c1 = ComposedPolicyNet(
        encoder={"type": "flat_mlp", "width": 64},
        memory={"type": "lstm", "hidden": 64},
        heads={"policy": "flat", "value": "local"},
        num_players=2,
        max_slots=4,
    )
    obs_flat = torch.zeros((2, FLAT_OBS_DIM), dtype=torch.float32)
    mask = torch.ones((2, 38), dtype=torch.bool)
    init_s1 = c1.initial_state(2)
    out1 = c1(obs_flat, state=init_s1, mask=mask)
    assert out1.logits.shape == (2, 38)
    assert out1.state.shape == (2, 128)

    # 2. Composed: deepsets + gru + pointer head
    c2 = ComposedPolicyNet(
        encoder={"type": "deepsets", "d_model": 32},
        memory={"type": "gru", "hidden": 64},
        heads={"policy": "pointer", "value": "privileged", "aux": ["belief"]},
        num_players=2,
        max_slots=4,
    )
    game = Game(RuleConfig(num_players=2, max_slots=4))
    game.reset(30)
    info = game.infoset(0)
    tok_batch = view_tokens([info, info])
    out2 = c2(tok_batch, state=None, mask=mask)
    assert out2.logits.shape == (2, 38)
    assert out2.state.shape == (2, 64)
    assert "belief" in out2.aux


def test_ppo_optimizer_and_schedules():
    model = LSTMFlatPolicyNet(in_dim=FLAT_OBS_DIM, hidden_dim=32, num_players=2, max_slots=4)
    rules = RuleConfig(num_players=2, max_slots=4)

    trainer = PPOTrainer(
        model=model,
        rules=rules,
        num_envs=4,
        rollout_steps=16,
        lr=1e-3,
        lr_schedule="cosine",
        optimizer_type="adamw",
        weight_decay=1e-4,
        clip_val_loss=True,
        c_e=0.02,
        c_e_end=0.005,
        epochs=1,
    )

    metrics = trainer.train_step()
    assert "lr" in metrics
    assert "entropy_coeff" in metrics
    assert metrics["loss"] is not None
