"""Tests for the RLCard-derived algorithms, the snapshot league and the visualizer hook."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from icecream import RuleConfig
from icecream_rl.agents.registry import build_agent
from icecream_rl.algos.cfr import CFRBudgetExceeded
from icecream_rl.algos.dqn import ReplayMemory
from icecream_rl.algos.nfsp import ReservoirBuffer
from icecream_rl.experiments.pipeline import TrainOptions, build_run, evaluate, train
from icecream_rl.experiments.store import checkpoint_info, default_temperature
from icecream_rl.league.selfplay import LeagueConfig, SnapshotLeague
from icecream_rl.rollout.multiseat import MultiSeatCollector, SeatTransition

QUIET = dict(progress="none", handle_signals=False, eval_every=0)
TINY_RULES = {
    "num_players": 2, "max_slots": 2, "initial_slots": 2, "initial_peeks": 1,
    "powers_enabled": False, "matching_enabled": False, "penalty_enabled": False,
    "max_turns": 2,
}


def cfg(algo, model=None, rules=None, **extra):
    c = {
        "name": "t", "seed": 1,
        "rules": rules or {"num_players": 2, "max_slots": 4},
        "algo": algo,
    }
    if model is not None:
        c["model"] = model
    c.update(extra)
    return c


SMALL = {"name": "flat_mlp", "hidden_dim": 16}
CASES = {
    "dqn": cfg({"name": "dqn", "num_envs": 2, "rollout_steps": 8, "replay_memory_init_size": 8}, SMALL),
    "nfsp": cfg(
        {"name": "nfsp", "num_envs": 2, "rollout_steps": 8, "anticipatory_param": 0.5,
         "batch_size": 8, "min_buffer_size_to_learn": 8, "q_replay_memory_init_size": 8},
        SMALL,
    ),
    "dmc": cfg(
        {"name": "dmc", "num_envs": 2, "rollout_steps": 16, "unroll_length": 4, "batch_size": 4},
        {"name": "dmc_mlp", "mlp_layers": [16]},
    ),
    "a2c": cfg({"name": "a2c", "num_envs": 2, "rollout_steps": 8}, SMALL),
    "imitation": cfg({"name": "imitation", "num_envs": 2, "rollout_steps": 8, "batch_size": 8}, SMALL),
    "tabular_q": cfg({"name": "tabular_q", "num_envs": 2, "rollout_steps": 8}),
    "cfr": cfg({"name": "cfr"}, rules=TINY_RULES),
}


# ---------------------------------------------------------------- trainers


@pytest.mark.parametrize("name", list(CASES))
def test_trainer_trains_saves_resumes_and_plays(name, tmp_path):
    c = CASES[name]
    setup = build_run(c, max_steps=64)
    res = train(setup, TrainOptions(**QUIET))
    assert res.stop_reason == "budget reached"

    path = str(tmp_path / f"{name}.pt")
    setup.trainer.save_checkpoint(path)
    resumed = build_run(c, max_steps=128)
    resumed.trainer.load_checkpoint(path)
    assert resumed.trainer.total_steps == res.total_steps

    agent = build_agent(f"ckpt:{path}")
    row = evaluate(setup.trainer, setup.rules, eval_deals=1, anchor_games=2, eval_seed=0)
    assert "policy_vs_heuristic_winrate" in row or "seat0_vs_heuristic_winrate" in row
    assert agent is not None


def test_per_seat_dqn_checkpoint_has_one_policy_per_seat(tmp_path):
    setup = build_run(cfg(
        {"name": "dqn", "num_envs": 2, "rollout_steps": 4},
        SMALL, rules={"num_players": 4, "max_slots": 4},
    ))
    path = str(tmp_path / "d.pt")
    setup.trainer.save_checkpoint(path)
    assert checkpoint_info(path).num_policies == 4
    agent = build_agent(f"ckpt:{path}#seat3")
    want = setup.trainer.models[3].state_dict()
    assert all(torch.equal(want[k], agent.model.state_dict()[k]) for k in want)


def test_stochastic_algorithms_sample_by_default():
    assert default_temperature("nfsp") == 1.0
    assert default_temperature("cfr") == 1.0
    assert default_temperature("dqn") == 0.0


def test_imitation_learns_the_teacher_and_warm_starts_ppo(tmp_path):
    c = cfg(
        {"name": "imitation", "num_envs": 8, "rollout_steps": 16, "batch_size": 64,
         "updates_per_step": 8, "lr": 0.003},
        {"name": "flat_mlp", "hidden_dim": 64},
    )
    setup = build_run(c, max_steps=3000)
    res = train(setup, TrainOptions(**QUIET))
    assert res.last_metrics["accuracy"] > 0.5  # the heuristic is easy to copy

    path = str(tmp_path / "bc.pt")
    setup.trainer.save_checkpoint(path)
    ppo = build_run(cfg({"name": "ppo", "num_envs": 2, "rollout_steps": 4},
                        {"name": "flat_mlp", "hidden_dim": 64}, init_from=path))
    want = setup.trainer.model.state_dict()
    got = ppo.trainer.model.state_dict()
    assert all(torch.equal(want[k], got[k]) for k in want)


# ------------------------------------------------------------------ pieces


def test_replay_memory_wraps_and_zeroes_terminal_next_state():
    mem = ReplayMemory(capacity=3, obs_dim=2, num_actions=4)
    for k in range(5):
        mem.save(SeatTransition(
            env=0, seat=0, obs=np.full(2, k), mask=np.ones(4, bool), action=k % 4,
            reward=float(k), done=(k == 4), next_obs=np.ones(2), next_mask=np.ones(4, bool),
        ))
    assert len(mem) == 3
    assert sorted(mem.reward.tolist()) == [2.0, 3.0, 4.0]
    last = int(np.argmax(mem.reward))
    assert mem.done[last] and not mem.next_mask[last].any()


def test_reservoir_buffer_keeps_capacity_and_samples():
    rng = np.random.default_rng(0)
    buf = ReservoirBuffer(capacity=10, obs_dim=1, num_actions=2)
    for k in range(1000):
        buf.add(np.array([k]), np.ones(2, bool), k % 2, rng)
    assert len(buf) == 10 and buf.add_calls == 1000
    # Uniform over the stream: kept items are spread out, not just the first 10.
    assert buf.obs.max() > 100
    obs, _, _ = buf.sample(5, rng)
    assert obs.shape == (5, 1)


def test_collector_emits_each_decision_once_with_own_next_state():
    rules = RuleConfig(num_players=3, max_slots=4)
    col = MultiSeatCollector(rules, num_envs=3, obs_view="flat", seed=0)
    out: list[SeatTransition] = []
    rng = np.random.default_rng(0)

    def policy(seat, idxs, obs, masks, infos):
        return np.array([rng.choice(np.flatnonzero(m)) for m in masks]), None

    col.collect(400, policy, out.append)
    assert out
    for t in out:
        if not t.done:
            assert t.next_info.seat == t.seat  # the seat's own next decision
        else:
            assert t.next_obs is None
    # Every seat that acted in a finished game receives a terminal transition.
    terminal = [t for t in out if t.done]
    assert col.episodes > 0 and len(terminal) >= col.episodes


def test_cfr_policies_are_distributions_and_budget_is_enforced():
    setup = build_run(cfg({"name": "cfr", "iterations_per_step": 3}, rules=TINY_RULES), max_steps=1)
    setup.trainer.train_step()
    for probs in setup.trainer.policy.values():
        assert abs(probs.sum() - 1.0) < 1e-6 and (probs >= 0).all()

    big = build_run(cfg({"name": "cfr", "max_nodes_per_iteration": 50}), max_steps=1)
    with pytest.raises(CFRBudgetExceeded):
        big.trainer.train_step()


# ------------------------------------------------------------------ league


def test_league_config_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        LeagueConfig.from_dict({"self_play_ratio": 0.5, "historical_ratio": 0.6, "anchor_ratio": 0.0})
    with pytest.raises(ValueError):
        LeagueConfig.from_dict({"bogus": 1})


def test_league_evicts_old_snapshots_and_uses_self_until_one_exists():
    lg = SnapshotLeague(LeagueConfig(max_snapshots=2, self_play_ratio=0.0,
                                     historical_ratio=1.0, anchor_ratio=0.0))
    assert lg.sample_opponent() is None  # no history yet: the learner plays
    for k in range(3):
        lg.add_snapshot(f"s{k}", [build_agent("random")])
    assert lg.snapshot_names == ["s1", "s2"] and lg.size() == 1 * 2
    assert lg.sample_opponent() is not None


def test_league_snapshots_are_taken_used_and_reloaded(tmp_path):
    out = str(tmp_path / "run")
    c = cfg(
        {"name": "ppo", "num_envs": 4, "rollout_steps": 8, "epochs": 1},
        {"name": "gru_flat", "hidden_dim": 16},
        league={"snapshot_every": 32, "max_snapshots": 2, "self_play_ratio": 0.0,
                "historical_ratio": 1.0, "anchor_ratio": 0.0},
    )
    opts = dict(QUIET, ckpt_every=0, snapshot_every=0)
    s = build_run(c, max_steps=128)
    train(s, TrainOptions(out_dir=out, **opts))
    assert s.trainer.league.size() == 2
    assert os.listdir(os.path.join(out, "league"))
    # With only historical opponents, every seat but the learner's is a snapshot.
    assert all(sum(c is None for c in row) == 1 for row in s.trainer._controllers)

    s2 = build_run(c, max_steps=160)
    train(s2, TrainOptions(out_dir=out, resume=True, **opts))
    assert s2.trainer.league.size() >= 1


def test_league_never_takes_every_seat_of_a_game():
    rules = RuleConfig(num_players=2, max_slots=4)
    lg = SnapshotLeague(LeagueConfig(self_play_ratio=0.0, historical_ratio=0.0, anchor_ratio=1.0))
    col = MultiSeatCollector(rules, num_envs=8, obs_view="flat", league=lg, seed=0)
    for i in range(8):
        col._start_episode(i)
        assert len(col.learner_seats(i)) >= 1


# -------------------------------------------------------------- visualizer


def test_visualizer_seats_trained_agents_and_refuses_mismatches(tmp_path):
    from icecream.visualizer import server
    from icecream_rl.play import make_factory

    setup = build_run(cfg({"name": "dqn", "num_envs": 2, "rollout_steps": 4}, SMALL,
                          rules={"num_players": 4, "max_slots": 4}))
    path = str(tmp_path / "d.pt")
    setup.trainer.save_checkpoint(path)
    server.register_player_type("agent:test", "test agent", make_factory(f"ckpt:{path}#seat1", None, "cpu"))
    try:
        session = server.LiveGameSession(
            RuleConfig(num_players=4, max_slots=4), seed=1,
            player_configs=[{"type": "human"}, {"type": "agent:test"},
                            {"type": "agent:test"}, {"type": "heuristic"}],
        )
        state = session.step_auto(max_steps=50)
        assert state["is_human_turn"] or state["is_terminal"]
        with pytest.raises(server.PlayerSetupError):
            server.LiveGameSession(
                RuleConfig(num_players=2, max_slots=4), seed=1,
                player_configs=[{"type": "human"}, {"type": "agent:test"}],
            )
    finally:
        server.PLAYER_TYPES.pop("agent:test", None)
