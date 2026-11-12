"""Tests for PPO training loop, Arena, and Tournaments."""

from __future__ import annotations

import os
import tempfile
import numpy as np
import pytest
import torch

from icecream import RuleConfig
from icecream_rl.agents.rule_based import HeuristicRLAgent, RandomRLAgent
from icecream_rl.algos.ppo import PPOTrainer
from icecream_rl.arena.arena import Arena
from icecream_rl.arena.ratings import Ratings
from icecream_rl.arena.tournament import Tournament
from icecream_rl.models.zoo.flat_models import FlatMLPPolicyNet
from icecream_rl.models.zoo.slot_transformer_gru import SlotTransformerGRU


def test_ppo_trainer_smoke_and_checkpoint():
    """Verify PPOTrainer runs, steps, and checkpoints cleanly."""
    model = FlatMLPPolicyNet(hidden_dim=32, num_players=2, max_slots=4)
    rules = RuleConfig(num_players=2, max_slots=4)
    trainer = PPOTrainer(
        model=model,
        rules=rules,
        num_envs=4,
        rollout_steps=16,
        epochs=1,
    )

    metrics = trainer.train_step()
    assert "loss" in metrics
    assert trainer.total_steps > 0

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test_ckpt.pt")
        manifest = trainer.save_checkpoint(ckpt_path)
        assert os.path.exists(ckpt_path)
        assert manifest.model_name == "FlatMLPPolicyNet"

        # Reload
        trainer.load_checkpoint(ckpt_path)
        assert trainer.total_steps == manifest.total_steps


def test_arena_duplicate_deals():
    """Verify Arena duplicate deals cancel deal luck."""
    rules = RuleConfig(num_players=2, max_slots=4)
    arena = Arena(rules=rules, n_games=10, duplicate_deals=True, seed=42)

    res = arena.play(
        HeuristicRLAgent(),
        RandomRLAgent(),
        name_a="Heuristic",
        name_b="Random",
    )
    assert res.n_games == 20  # 10 seeds * 2 games per seed
    assert res.a_wins > res.b_wins  # Heuristic should win


def test_tournament_and_ratings():
    """Verify Tournament computes payoff matrix and ratings."""
    rules = RuleConfig(num_players=2, max_slots=4)
    arena = Arena(rules=rules, n_games=5, duplicate_deals=True, seed=99)

    agents = {
        "heuristic": HeuristicRLAgent(),
        "random": RandomRLAgent(),
    }
    tourney = Tournament(agents)
    t_res = tourney.round_robin(arena)

    assert t_res.payoff_matrix.shape == (2, 2)
    # Heuristic vs random winrate > 0.5
    assert t_res.payoff_matrix[0, 1] > 0.5

    ratings = Ratings(t_res)
    board = ratings.leaderboard()
    assert len(board) == 2
    assert board[0].name == "heuristic"
    assert board[0].rank == 1


def _tr(env, value, reward=0.0, done=False):
    from icecream_rl.rollout.collector import Transition

    return Transition(
        obs=None, mask=np.zeros(1, dtype=bool), action=0, logprob=0.0,
        value=value, reward=reward, done=done, env_idx=env,
    )


def test_open_tail_is_held_and_bootstraps_the_rest():
    """A game cut off by the rollout keeps its last decision for the next one."""
    from icecream_rl.rollout.collector import TrajectoryBuffer

    buf = TrajectoryBuffer(gamma=1.0, gae_lambda=1.0)
    buf.add(_tr(0, value=0.1))
    buf.add(_tr(1, value=0.2, reward=1.0, done=True))  # finished game
    buf.add(_tr(0, value=0.7))  # env 0 still running: held back
    buf.hold_open_tails()
    buf.hold_open_tails()  # idempotent
    assert [tr.env_idx for tr in buf.transitions] == [0, 1]
    adv, ret = buf.compute_gae()
    assert ret[0] == pytest.approx(0.7)  # bootstrapped from the held decision
    assert ret[1] == pytest.approx(1.0)  # terminal: no bootstrap

    buf.begin_rollout()
    assert len(buf) == 1 and buf.transitions[0].value == pytest.approx(0.7)
    buf.add(_tr(0, value=0.0, reward=-1.0, done=True))
    buf.hold_open_tails()
    _, ret = buf.compute_gae()
    assert list(ret) == pytest.approx([-1.0, -1.0])  # the held decision sees the outcome


def test_ppo_rollout_values_match_the_trained_critic():
    """Rollout values come from the critic with its privileged input, as in the update."""
    from icecream_rl.algos.ppo import PPOTrainer
    from icecream_rl.models.registry import build_model

    torch.manual_seed(0)
    model = build_model({"name": "gru_flat", "hidden_dim": 32})
    with torch.no_grad():
        model.value_head.weight.normal_()  # make the privileged input matter
    trainer = PPOTrainer(model, num_envs=4, rollout_steps=8)
    trainer.collect_rollouts()
    trs = trainer.buffer.transitions
    obs = torch.from_numpy(np.stack([tr.obs for tr in trs])).float()
    masks = torch.from_numpy(np.stack([tr.mask for tr in trs])).bool()
    priv = torch.from_numpy(np.stack([tr.privileged for tr in trs])).float()
    state = torch.from_numpy(np.stack([tr.state for tr in trs])).float()
    with torch.no_grad():
        value = model(obs, state=state, mask=masks, privileged=priv).value
    assert np.allclose(value.numpy(), [tr.value for tr in trs], atol=1e-5)


def test_mappo_privileged_state_is_taken_before_the_step():
    from icecream_rl.algos.mappo import MAPPOTrainer
    from icecream_rl.models.registry import build_model
    from icecream_rl.obs.privileged import encode_privileged_state

    trainer = MAPPOTrainer(build_model({"name": "flat_mlp", "hidden_dim": 16}), num_envs=4, rollout_steps=1)
    before = [encode_privileged_state(g) for g in trainer.env.batch_game.games]
    trainer.collect_rollouts()
    trs = [tr for buf in trainer.buffers for tr in buf.transitions]
    assert len(trs) == 4
    for tr in trs:
        assert np.array_equal(tr.privileged, before[tr.env_idx])


@pytest.mark.parametrize("name", ["gru_flat", "lstm_flat"])
def test_update_replays_recurrent_memory(name):
    """The update scores decisions with the memory they were made with, and trains it."""
    from icecream_rl.algos.recurrent import sequence_forward
    from icecream_rl.models.registry import build_model

    torch.manual_seed(0)
    model = build_model({"name": name, "hidden_dim": 32})
    trainer = PPOTrainer(model, num_envs=4, rollout_steps=24)
    trainer.collect_rollouts()
    trainer.buffer.hold_open_tails()
    trs = trainer.buffer.transitions
    obs = torch.from_numpy(np.stack([tr.obs for tr in trs])).float().requires_grad_(True)
    masks = torch.from_numpy(np.stack([tr.mask for tr in trs])).bool()
    priv = torch.from_numpy(np.stack([tr.privileged for tr in trs])).float()
    actions = torch.tensor([int(tr.action) for tr in trs])

    out = sequence_forward(model, obs, masks, priv, trs)
    logp = torch.distributions.Categorical(logits=out.logits).log_prob(actions)
    # Before any gradient step the policy is unchanged, so the PPO ratio is 1.
    assert np.allclose(logp.detach().numpy(), [tr.logprob for tr in trs], atol=1e-5)
    assert np.allclose(out.value.detach().numpy(), [tr.value for tr in trs], atol=1e-5)

    # A later decision depends on an earlier observation of the same game.
    last: dict[int, int] = {}
    pair = None
    for i, tr in enumerate(trs):
        prev = last.get(tr.env_idx)
        if prev is not None and not trs[prev].done:
            pair = (prev, i)
            break
        last[tr.env_idx] = i
    assert pair is not None
    out.value[pair[1]].backward()
    assert obs.grad[pair[0]].abs().sum() > 0



@pytest.mark.parametrize("algo", ["ppo", "mappo"])
def test_shaping_is_potential_based_between_decisions(algo, monkeypatch):
    """Shaping terms chain from one decision of a seat to its next, and close at the end.

    Each ``gamma*Phi(s') - Phi(s)`` term must use, as ``s'``, the very infoset
    the same seat next decides from (so opponents' turns are inside it), and
    every finished chain must end with the terminal ``-Phi(s)`` term. Then the
    shaping telescopes over each seat's game.
    """
    from icecream_rl.models.registry import build_model

    mod = __import__(f"icecream_rl.algos.{algo}", fromlist=["x"])
    calls: list[tuple[str, int, int | None]] = []
    real_shaped, real_term = mod.compute_shaped_reward, mod.compute_terminal_shaping

    def shaped(prev, curr, gamma=1.0, weight=0.1):
        calls.append(("shape", id(prev), id(curr)))
        return real_shaped(prev, curr, gamma=gamma, weight=weight)

    def term(prev, weight=0.1):
        calls.append(("term", id(prev), None))
        return real_term(prev, weight=weight)

    monkeypatch.setattr(mod, "compute_shaped_reward", shaped)
    monkeypatch.setattr(mod, "compute_terminal_shaping", term)

    torch.manual_seed(0)
    model = build_model({"name": "flat_mlp", "hidden_dim": 16})
    if algo == "ppo":
        trainer = PPOTrainer(model, num_envs=2, rollout_steps=300)
    else:
        from icecream_rl.algos.mappo import MAPPOTrainer
        trainer = MAPPOTrainer(model, num_envs=2, rollout_steps=300)
    keep = []  # hold the infosets alive so ids are not reused
    real_infosets = trainer.env.infosets
    monkeypatch.setattr(trainer.env, "infosets", lambda: keep.append(real_infosets()) or keep[-1])
    trainer.collect_rollouts()

    # Each decision infoset is closed exactly once as ``prev``; every ``s'``
    # of a shaping term is closed later (or is still pending at the end).
    closed = [c[1] for c in calls]
    assert len(closed) == len(set(closed)), "a decision was shaped twice"
    pending = trainer._pending if algo == "ppo" else {
        (p, e): v for p, d in enumerate(trainer._pending) for e, v in d.items()
    }
    pending_ids = {id(info) for _, info in pending.values()}
    closed_set = set(closed)
    for kind, _, nxt in calls:
        if kind == "shape":
            assert nxt in closed_set or nxt in pending_ids, "shaping chain broken"
    assert any(c[0] == "term" for c in calls), "no terminal -Phi(s) term"
