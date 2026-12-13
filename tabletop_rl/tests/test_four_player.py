"""Tests for 4-player independent-learner training.

These cover the paths a long 4-player run depends on and that nothing exercised
before: heterogeneous MAPPO at four seats, per-env GAE grouping, terminal reward
credit for every seat, checkpoint resume with four policies, and the
seat-balanced multiplayer arena.

Run these before starting a long run:

    cd training && python -m pytest tests/test_four_player.py -v
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch

from icecream import ActionLayout, RuleConfig
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.agents.registry import build_agent
from icecream_rl.algos.mappo import MAPPOTrainer
from icecream_rl.arena.multiplayer import MultiplayerArena, format_multiplayer_table
from icecream_rl.models.registry import build_model
from icecream_rl.rollout.collector import TrajectoryBuffer, Transition

RULES_4P = RuleConfig(num_players=4, max_slots=4)


def four_models(hidden_dim: int = 32):
    """Four independently initialized 4-player policies."""
    return [
        build_model(
            {
                "name": "gru_flat",
                "hidden_dim": hidden_dim,
                "num_players": 4,
                "max_slots": 4,
            }
        )
        for _ in range(4)
    ]


def make_trainer(**kw):
    defaults = dict(
        model=four_models(),
        rules=RULES_4P,
        shared_policy=False,
        num_envs=4,
        rollout_steps=24,
        epochs=1,
    )
    defaults.update(kw)
    return MAPPOTrainer(**defaults)


# --------------------------------------------------------------- action space


def test_four_player_action_space_is_wider_than_two():
    """The action space grows with the opponent count, so models must match."""
    assert ActionLayout(2, 4).total_actions == 38
    assert ActionLayout(4, 4).total_actions == 78


def test_trainer_rejects_model_with_wrong_action_space():
    """A model left at the default 2 players must not silently train at 4."""
    wrong = [build_model({"name": "gru_flat", "hidden_dim": 32}) for _ in range(4)]
    with pytest.raises(ValueError, match="action space"):
        MAPPOTrainer(
            model=wrong,
            rules=RULES_4P,
            shared_policy=False,
            num_envs=2,
            rollout_steps=4,
        )


def test_four_models_are_independent():
    """Heterogeneous mode must build four distinct parameter sets."""
    trainer = make_trainer(rollout_steps=4)
    assert len(trainer.models) == 4
    assert len(trainer.optimizers) == 4
    ids = {id(m) for m in trainer.models}
    assert len(ids) == 4, "seats share a model object"
    # Distinct initializations, not copies of one network.
    w0 = trainer.models[0].policy_head.weight
    for other in trainer.models[1:]:
        assert not torch.allclose(w0, other.policy_head.weight)


# -------------------------------------------------------------- training step


def test_four_player_train_step_updates_every_seat():
    trainer = make_trainer()
    before = [
        [p.detach().clone() for p in m.parameters()] for m in trainer.models
    ]
    metrics = trainer.train_step()

    assert metrics["steps"] == 4 * 24
    for p in range(4):
        assert f"p{p}_loss" in metrics
        assert f"p{p}_entropy" in metrics
        assert f"p{p}_samples" in metrics
        assert metrics[f"p{p}_samples"] > 0, f"seat {p} collected no data"

    for p, m in enumerate(trainer.models):
        changed = any(
            not torch.allclose(a, b)
            for a, b in zip(before[p], (q.detach() for q in m.parameters()))
        )
        assert changed, f"seat {p} parameters did not update"


def test_each_seat_gets_a_fair_share_of_samples():
    """With four symmetric seats, sample counts should be roughly balanced."""
    trainer = make_trainer(num_envs=8, rollout_steps=64)
    metrics = trainer.train_step()
    counts = np.array([metrics[f"p{p}_samples"] for p in range(4)])
    # Each game still running keeps a seat's last decision for the next rollout.
    held = sum(len(buf._held) for buf in trainer.buffers)
    assert counts.sum() + held == 8 * 64
    # No seat should be starved; allow generous slack for turn-order effects.
    assert counts.min() > 0.5 * counts.mean(), counts


def test_transitions_carry_env_index():
    trainer = make_trainer(rollout_steps=8)
    trainer.collect_rollouts()
    for p, buf in enumerate(trainer.buffers):
        assert len(buf) > 0
        for tr in buf.transitions:
            assert tr.env_idx is not None, f"seat {p} transition missing env_idx"
            assert 0 <= tr.env_idx < trainer.num_envs


# ------------------------------------------------------- terminal reward credit


def test_finished_games_credit_all_four_seats():
    """Every seat that played must see the outcome, not just the last to act.

    Without this, three of four seats learn only from shaping rewards and GAE
    bootstraps across episode boundaries.
    """
    trainer = make_trainer(num_envs=8, rollout_steps=256)
    trainer.collect_rollouts()

    done_per_seat = [
        sum(1 for tr in buf.transitions if tr.done) for buf in trainer.buffers
    ]
    assert all(d > 0 for d in done_per_seat), (
        f"some seat never observed a terminal transition: {done_per_seat}"
    )
    # Games end for all seats at once, so the counts should be close.
    assert max(done_per_seat) - min(done_per_seat) <= max(
        2, int(0.5 * max(done_per_seat))
    ), done_per_seat


def test_terminal_rewards_are_non_trivial():
    """Terminal transitions should carry real outcome signal, not just shaping."""
    trainer = make_trainer(num_envs=8, rollout_steps=256)
    trainer.collect_rollouts()
    terminal_rewards = [
        tr.reward for buf in trainer.buffers for tr in buf.transitions if tr.done
    ]
    assert terminal_rewards
    assert max(abs(r) for r in terminal_rewards) > 0.05, (
        "terminal rewards look like shaping only"
    )


# ------------------------------------------------------------------- GAE


def test_gae_groups_by_environment():
    """GAE must not bootstrap a value across two different games."""
    buf = TrajectoryBuffer(gamma=0.99, gae_lambda=0.95)
    plan = [(0, 1.0, 0.5, False), (1, 9.0, 9.0, False),
            (0, 2.0, 0.6, True), (1, 8.0, 8.0, True)]
    for env, r, v, d in plan:
        buf.add(Transition(obs=None, mask=np.zeros(1, bool), action=0,
                           logprob=0.0, value=v, reward=r, done=d, env_idx=env))
    adv, _ = buf.compute_gae()

    # Env 0's first step must bootstrap from env 0's second step (value 0.6),
    # not from env 1's interleaved step (value 9.0). Env 0's second step is
    # terminal, so its advantage is just 2.0 - 0.6, and that carries back.
    last_adv = 2.0 - 0.6
    expected = 1.0 + 0.99 * 0.6 - 0.5 + 0.99 * 0.95 * last_adv
    assert abs(adv[0] - expected) < 1e-5, (adv[0], expected)
    assert abs(adv[2] - last_adv) < 1e-5


def test_gae_without_env_index_is_unchanged():
    """Buffers built by other code paths keep the original flat behaviour."""
    buf = TrajectoryBuffer(gamma=1.0, gae_lambda=1.0)
    for i in range(4):
        buf.add(Transition(obs=None, mask=np.zeros(1, bool), action=0,
                           logprob=0.0, value=0.0, reward=1.0, done=False))
    adv, ret = buf.compute_gae()
    # Undiscounted, no terminals, zero values: advantage is the reward-to-go.
    assert np.allclose(adv, [4.0, 3.0, 2.0, 1.0])
    assert np.allclose(ret, adv)


# ------------------------------------------------------------- checkpointing


def test_checkpoint_roundtrip_restores_all_four_seats():
    trainer = make_trainer(rollout_steps=8)
    trainer.train_step()
    steps = trainer.total_steps

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        trainer.save_checkpoint(path)

        fresh = make_trainer(rollout_steps=8)
        # Sanity: a fresh trainer genuinely differs before loading.
        assert not torch.allclose(
            trainer.models[2].policy_head.weight,
            fresh.models[2].policy_head.weight,
        )

        fresh.load_checkpoint(path)
        assert fresh.total_steps == steps
        for p in range(4):
            for a, b in zip(
                trainer.models[p].parameters(), fresh.models[p].parameters()
            ):
                assert torch.allclose(a, b), f"seat {p} weights not restored"


def test_resumed_trainer_keeps_training():
    """A resumed run must take further updates without error."""
    trainer = make_trainer(rollout_steps=8)
    trainer.train_step()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        trainer.save_checkpoint(path)
        fresh = make_trainer(rollout_steps=8)
        fresh.load_checkpoint(path)
        m = fresh.train_step()
        assert m["steps"] > trainer.total_steps - 1


def test_checkpoint_rejects_mismatched_ruleset():
    """4-player weights must not load into a 2-player run."""
    trainer = make_trainer(rollout_steps=4)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        trainer.save_checkpoint(path)

        two_p = MAPPOTrainer(
            model=[
                build_model({"name": "gru_flat", "hidden_dim": 32})
                for _ in range(2)
            ],
            rules=RuleConfig(num_players=2, max_slots=4),
            shared_policy=False,
            num_envs=2,
            rollout_steps=4,
        )
        with pytest.raises(ValueError, match="rules_hash"):
            two_p.load_checkpoint(path)


def test_shared_checkpoint_broadcasts_into_heterogeneous():
    """A shared-policy run can seed four independent learners."""
    shared = MAPPOTrainer(
        model=build_model(
            {"name": "gru_flat", "hidden_dim": 32,
             "num_players": 4, "max_slots": 4}
        ),
        rules=RULES_4P,
        shared_policy=True,
        num_envs=2,
        rollout_steps=8,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shared.pt")
        shared.save_checkpoint(path)

        hetero = make_trainer(rollout_steps=8)
        hetero.load_checkpoint(path)
        for m in hetero.models:
            for a, b in zip(shared.model.parameters(), m.parameters()):
                assert torch.allclose(a, b)


# ---------------------------------------------------------- multiplayer arena


def test_multiplayer_arena_runs_four_neural_agents():
    models = four_models()
    agents = [NeuralAgent(model=m, temperature=0.0) for m in models]
    res = MultiplayerArena(rules=RULES_4P, n_deals=3, seed=7).play(
        agents, ["s0", "s1", "s2", "s3"]
    )
    assert res.n_games == 12  # 3 deals x 4 rotations
    assert abs(sum(res.winrate(n) for n in res.names) - 1.0) < 1e-6
    for n in res.names:
        assert len(res.seat_mean_score[n]) == 4
        assert all(np.isfinite(v) for v in res.seat_mean_score[n])
    assert format_multiplayer_table(res).startswith("| rank |")


def test_multiplayer_arena_mixes_learners_and_anchors():
    model = four_models()[0]
    table = [NeuralAgent(model=model, temperature=0.0)] + [
        build_agent("heuristic") for _ in range(3)
    ]
    res = MultiplayerArena(rules=RULES_4P, n_deals=2, seed=11).play(
        table, ["learner", "h0", "h1", "h2"]
    )
    assert res.n_games == 8
    assert 0.0 <= res.winrate("learner") <= 1.0


def test_multiplayer_arena_rejects_wrong_agent_count():
    with pytest.raises(ValueError, match="Expected 4 agents"):
        MultiplayerArena(rules=RULES_4P, n_deals=1).play(
            [build_agent("random")], ["only"]
        )
