"""Tests for Multi-Agent PPO (MAPPO) trainer, model profiling, and recurrent state isolation."""

import os
import tempfile
import numpy as np
import pytest
import torch

from icecream import RuleConfig
from icecream_rl.algos import (
    MAPPOTrainer,
    TRAINER_REGISTRY,
    build_trainer,
    get_model_summary,
)
from icecream_rl.models.registry import build_model
from icecream_rl.models.zoo.flat_models import GRUFlatPolicyNet


def test_mappo_registration():
    """Verify MAPPO is registered in TRAINER_REGISTRY and resolvable via build_trainer."""
    assert "mappo" in TRAINER_REGISTRY
    rules = RuleConfig(num_players=2, max_slots=4)
    model = build_model({"name": "gru_flat", "hidden_dim": 64})
    trainer = build_trainer({"name": "mappo", "num_envs": 2, "rollout_steps": 4}, model=model, rules=rules)
    assert isinstance(trainer, MAPPOTrainer)


def test_model_summary_profiler():
    """Verify model architecture summary accurately captures dimensions and parameter counts."""
    model = build_model({"name": "gru_flat", "hidden_dim": 128})
    summary = get_model_summary(model)

    assert summary["class_name"] == "GRUFlatPolicyNet"
    assert summary["obs_view"] == "flat"
    assert summary["hidden_dim"] == 128
    assert summary["total_params"] > 0
    assert summary["trainable_params"] == summary["total_params"]


def test_recurrent_state_isolation_between_seats():
    """Verify Player 0 and Player 1 maintain independent recurrent memory states."""
    rules = RuleConfig(num_players=2, max_slots=4)
    model = build_model({"name": "gru_flat", "hidden_dim": 64})
    trainer = MAPPOTrainer(
        model=model,
        rules=rules,
        num_envs=4,
        rollout_steps=8,
    )

    # Initial states should be distinct tensors
    h_p0 = trainer.recurrent_states[0]
    h_p1 = trainer.recurrent_states[1]
    assert h_p0 is not h_p1
    assert h_p0.shape == (4, 64)
    assert h_p1.shape == (4, 64)

    # Manually modify player 0 state in env 0
    h_p0[0, 0] = 42.0
    # Player 1 state in env 0 must remain unchanged
    assert h_p1[0, 0] == 0.0


def test_terminal_done_resets_recurrent_states():
    """Verify that when an environment terminates, all seats in that env have their state reset."""
    rules = RuleConfig(num_players=2, max_slots=4)
    model = build_model({"name": "gru_flat", "hidden_dim": 64})
    trainer = MAPPOTrainer(
        model=model,
        rules=rules,
        num_envs=4,
        rollout_steps=8,
    )

    # Inject values for env 2 across both players
    trainer.recurrent_states[0][2].fill_(10.0)
    trainer.recurrent_states[1][2].fill_(20.0)

    # Reset env 2
    trainer._reset_env_recurrent_states(2)

    assert torch.all(trainer.recurrent_states[0][2] == 0.0)
    assert torch.all(trainer.recurrent_states[1][2] == 0.0)


def test_simultaneous_rollout_collection():
    """Verify that rollouts collect transitions from both seats simultaneously."""
    rules = RuleConfig(num_players=2, max_slots=4)
    model = build_model({"name": "gru_flat", "hidden_dim": 64})
    trainer = MAPPOTrainer(
        model=model,
        rules=rules,
        num_envs=4,
        rollout_steps=16,
    )

    trainer.collect_rollouts()

    buf0 = trainer.buffers[0]
    buf1 = trainer.buffers[1]

    # Both players must have collected transitions
    assert len(buf0) > 0
    assert len(buf1) > 0
    assert sum(len(b) for b in trainer.buffers) == 4 * 16

    # Verify transitions contain required CTDE privileged state and valid masks
    tr = buf0.transitions[0]
    assert tr.privileged is not None
    assert tr.mask is not None
    assert tr.belief_target is not None


def test_mappo_train_step_shared_policy():
    """Verify a complete MAPPO training step using parameter sharing."""
    rules = RuleConfig(num_players=2, max_slots=4)
    model = build_model({"name": "gru_flat", "hidden_dim": 64})
    trainer = MAPPOTrainer(
        model=model,
        rules=rules,
        shared_policy=True,
        num_envs=4,
        rollout_steps=8,
        epochs=2,
    )

    metrics = trainer.train_step()
    assert "loss" in metrics
    assert "policy_loss" in metrics
    assert "value_loss" in metrics
    assert "p0_samples" in metrics
    assert "p1_samples" in metrics
    assert metrics["steps"] == 4 * 8


def test_mappo_train_step_heterogeneous():
    """Verify MAPPO with independent models for Player 0 and Player 1."""
    rules = RuleConfig(num_players=2, max_slots=4)
    model_0 = build_model({"name": "gru_flat", "hidden_dim": 64})
    model_1 = build_model({"name": "gru_flat", "hidden_dim": 64})
    trainer = MAPPOTrainer(
        model={"player_0": model_0, "player_1": model_1},
        rules=rules,
        shared_policy=False,
        num_envs=4,
        rollout_steps=8,
        epochs=1,
    )

    metrics = trainer.train_step()
    assert "loss" in metrics
    assert metrics["steps"] == 4 * 8


def test_mappo_checkpoint_save_and_load():
    """Verify checkpoint save and load roundtrip with CheckpointManifest."""
    rules = RuleConfig(num_players=2, max_slots=4)
    model = build_model({"name": "gru_flat", "hidden_dim": 64})
    trainer = MAPPOTrainer(
        model=model,
        rules=rules,
        num_envs=2,
        rollout_steps=4,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "mappo_test.pt")
        manifest = trainer.save_checkpoint(ckpt_path)

        assert manifest.algo_name == "mappo"
        assert manifest.model_name == "GRUFlatPolicyNet"
        assert os.path.exists(ckpt_path)

        # Load into a new trainer instance
        model_new = build_model({"name": "gru_flat", "hidden_dim": 64})
        trainer_new = MAPPOTrainer(
            model=model_new,
            rules=rules,
            num_envs=2,
            rollout_steps=4,
        )
        trainer_new.load_checkpoint(ckpt_path)

        # Verify weights match
        for p1, p2 in zip(trainer.model.parameters(), trainer_new.model.parameters()):
            assert torch.allclose(p1, p2)
