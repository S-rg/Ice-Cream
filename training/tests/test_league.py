"""Tests for the population league: routing, matchmaking, ratings, budgets, resume."""

from __future__ import annotations

import copy
import csv
import os

import numpy as np
import pytest
import torch

from icecream import RuleConfig
from icecream_rl.agents.registry import build_agent
from icecream_rl.experiments.run import build_parser, handle_league
from icecream_rl.league.population import PopulationLeague
from icecream_rl.league.ratings import PlackettLuceRatings, ranks_from_scores
from icecream_rl.rollout.multiseat import MultiSeatCollector, learner_index

SMALL = {"name": "flat_mlp", "hidden_dim": 16}


def league_cfg(**league):
    block = {"num_envs": 4, "steps_per_round": 8, "budget_per_learner": 400,
             "snapshot_every": 2, "max_snapshots_per_learner": 2, "checkpoint_every": 0,
             "print_every": 0}
    block.update(league)
    return {
        "name": "t", "seed": 3, "rules": {"num_players": 4},
        "league": block,
        "learners": [
            {"id": "dqn", "algo": {"name": "dqn", "replay_memory_init_size": 8}, "model": SMALL},
            {"id": "nfsp", "algo": {"name": "nfsp", "batch_size": 8, "min_buffer_size_to_learn": 8,
                                     "q_replay_memory_init_size": 8}, "model": SMALL},
            {"id": "dmc", "algo": {"name": "dmc", "unroll_length": 2, "batch_size": 4},
             "model": {"name": "dmc_mlp", "mlp_layers": [16]}},
            {"id": "tq", "algo": {"name": "tabular_q"}},
        ],
    }


# ------------------------------------------------------------- collector


def test_collector_sends_each_transition_only_to_the_learner_that_made_it():
    rules = RuleConfig(num_players=4)
    heuristic = build_agent("heuristic")
    lineups = [[0, 1, heuristic, 1], [1, 0, 0, heuristic]]
    calls = {0: 0, 1: 0}
    seen: dict[int, list] = {0: [], 1: []}

    def lineup(env):
        return list(lineups[env % 2])

    col = MultiSeatCollector(rules, 4, obs_view="flat", seed=0, lineup_fn=lineup)

    def make_policy(k):
        def policy(seat, idxs, obs, masks, infos):
            for i in idxs:
                assert learner_index(col.controllers[i][seat]) == k
            calls[k] += len(idxs)
            return np.array([np.flatnonzero(m)[0] for m in masks]), None
        return policy

    def make_emit(k):
        def emit(t):
            assert learner_index(col.controllers[t.env][t.seat]) == k
            seen[k].append(t)
        return emit

    for _ in range(300):
        col.step_many([make_policy(0), make_policy(1)], [make_emit(0), make_emit(1)])
    assert calls[0] and calls[1]
    assert any(t.done for t in seen[0]) and any(t.done for t in seen[1])


# ------------------------------------------------------------ matchmaking


def test_every_table_has_distinct_members_and_at_least_one_learner():
    lg = PopulationLeague(league_cfg(anchor_seat_prob=0.5, snapshot_seat_prob=0.4))
    lg.take_snapshots()
    learners = {l.id for l in lg.learners}
    for env in range(400):
        lg._lineup(env % lg.config.num_envs)
        ids = lg.lineups[env % lg.config.num_envs]
        assert len(ids) == 4 and len(set(ids)) == 4
        assert learners & set(ids)


def test_league_refuses_unsupported_algorithms_and_too_few_members():
    bad = league_cfg()
    bad["learners"][0] = {"id": "cfr", "algo": {"name": "cfr"}}
    with pytest.raises(ValueError, match="cannot train in a population league"):
        PopulationLeague(bad)
    small = league_cfg(anchors=["heuristic"])
    small["learners"] = small["learners"][:2]
    with pytest.raises(ValueError, match="distinct members"):
        PopulationLeague(small)


# --------------------------------------------------------------- ratings


def test_ratings_match_the_reference_model_and_respect_fixed_members():
    r = PlackettLuceRatings(tau=0.0)
    r.update(["a", "b"], [0, 1])
    assert r.get("a").mu == pytest.approx(27.63523, abs=1e-4)  # openskill's PL result
    assert r.get("b").mu == pytest.approx(22.36477, abs=1e-4)
    assert r.get("a").sigma == pytest.approx(8.06551, abs=1e-4)

    r = PlackettLuceRatings()
    r.add("anchor", fixed=True)
    for _ in range(50):
        r.update(["best", "anchor", "worst"], [0, 1, 2])
    assert r.get("anchor").mu == 25.0 and r.get("anchor").ordinal == 25.0
    assert r.get("best").mu > 25.0 > r.get("worst").mu
    assert ranks_from_scores([5, 3, 5, 9]) == [1, 0, 1, 2]
    with pytest.raises(ValueError):
        r.update(["best", "best"], [0, 1])


# ---------------------------------------------------------------- league


def test_league_trains_every_learner_to_an_even_budget_and_rates_everyone(tmp_path):
    out = str(tmp_path / "lg")
    lg = PopulationLeague(league_cfg(), out_dir=out)
    before = {l.id: copy.deepcopy(l.trainer.models[0].state_dict())
              for l in lg.learners if hasattr(l.trainer, "models")}
    res = lg.run(handle_signals=False, quiet=True)
    assert res.stop_reason == "budget reached"

    decisions = [l.decisions for l in lg.learners]
    assert min(decisions) >= 400
    assert max(decisions) - min(decisions) <= 0.25 * min(decisions)
    for l in lg.learners:  # every network actually trained
        if l.id in before:
            after = l.trainer.models[0].state_dict()
            assert any(not torch.equal(before[l.id][k], after[k]) for k in after)
    assert lg.learners[3].trainer.q_table  # tabular Q filled its table

    board = {row["member"]: row for row in res.leaderboard}
    assert board["heuristic"]["rating"] == 25.0
    assert all(board[l.id]["games"] > 0 for l in lg.learners)
    assert len(lg.snapshots) == 2 * len(lg.learners)  # capped per learner
    assert all(lg.kind_of(m) != "evicted" for m in board)
    assert sorted(os.listdir(os.path.join(out, "snapshots"))) == sorted(
        os.path.basename(s.path) for s in lg.snapshots.values()
    )
    for name in ("ratings.csv", "learners.csv", "games.csv", "state.json", "config_used.yaml"):
        assert os.path.getsize(os.path.join(out, name)) > 0
    with open(os.path.join(out, "games.csv"), newline="") as f:
        assert sum(1 for _ in csv.DictReader(f)) == lg.games

    # A learner's checkpoint is an ordinary playable agent.
    agent = build_agent(f"ckpt:{os.path.join(out, 'learners', 'dqn.pt')}")
    assert agent is not None


def test_league_resumes_where_it_stopped(tmp_path):
    out = str(tmp_path / "lg")
    lg = PopulationLeague(league_cfg(), out_dir=out)
    lg.run(max_rounds=3, handle_signals=False, quiet=True)

    again = PopulationLeague(league_cfg(), out_dir=out, resume=True)
    assert again.round == 3 and again.games == lg.games
    assert [l.decisions for l in again.learners] == [l.decisions for l in lg.learners]
    assert set(again.snapshots) == set(lg.snapshots)
    for mid, r in lg.ratings.table.items():
        assert again.ratings.get(mid).mu == pytest.approx(r.mu)
    w0 = lg.learners[0].trainer.models[0].state_dict()
    w1 = again.learners[0].trainer.models[0].state_dict()
    assert all(torch.equal(w0[k], w1[k]) for k in w0)

    again.run(max_rounds=2, handle_signals=False, quiet=True)
    assert again.round == 5


def test_league_command_line(tmp_path):
    import yaml

    path = tmp_path / "league.yaml"
    path.write_text(yaml.safe_dump(league_cfg()))
    out = tmp_path / "run"
    args = build_parser().parse_args(
        ["league", str(path), "--out", str(out), "--rounds", "2", "--print-every", "0"]
    )
    handle_league(args)
    assert (out / "state.json").exists()


def test_the_same_algorithm_can_join_twice_with_its_own_networks_and_settings():
    cfg = league_cfg()
    cfg["learners"] = [
        {"algo": {"name": "dqn", "lr": 1e-3, "replay_memory_init_size": 8},
         "model": {"name": "flat_mlp", "hidden_dim": 16}},
        {"algo": {"name": "dqn", "lr": 1e-4, "replay_memory_init_size": 8},
         "model": {"name": "flat_mlp", "hidden_dim": 32}},
        {"id": "dqn_wide", "algo": {"name": "dqn", "replay_memory_init_size": 8},
         "model": {"name": "flat_mlp", "hidden_dim": 64}},
    ]
    lg = PopulationLeague(cfg)
    assert [l.id for l in lg.learners] == ["dqn", "dqn_2", "dqn_wide"]
    nets = [l.trainer.models[0] for l in lg.learners]
    assert [n.trunk[0].out_features for n in nets] == [16, 32, 64]
    assert [l.trainer.learners[0].optimizer.param_groups[0]["lr"] for l in lg.learners[:2]] == [1e-3, 1e-4]
    params = [{id(p) for p in n.parameters()} for n in nets]
    assert not (params[0] & params[1]) and not (params[1] & params[2])
    lg.run(max_rounds=3, handle_signals=False, quiet=True)
    assert all(lg.ratings.get(l.id).games > 0 for l in lg.learners)

    dup = league_cfg()
    dup["learners"][1]["id"] = "dqn"
    with pytest.raises(ValueError, match="unique"):
        PopulationLeague(dup)


# ------------------------------------------------------- on-policy learners

GRU = {"name": "gru_flat", "hidden_dim": 16}


def onpolicy_cfg(**league):
    c = league_cfg(**league)
    c["learners"] = [
        {"id": "ppo", "algo": {"name": "ppo"}, "model": GRU},
        {"id": "a2c", "algo": {"name": "a2c"}, "model": SMALL},
        {"id": "mappo", "algo": {"name": "mappo", "shared_policy": False}, "model": GRU},
        {"id": "ppo_tokens", "algo": {"name": "ppo"},
         "model": {"name": "deepsets_gru", "d_model": 16, "d_rnn": 16}},
    ]
    return c


def _weights(trainer):
    return {k: v.clone() for k, v in trainer.model.state_dict().items()}


def test_ppo_a2c_and_mappo_train_in_a_league_and_leave_playable_snapshots(tmp_path):
    out = str(tmp_path / "lg")
    lg = PopulationLeague(onpolicy_cfg(), out_dir=out)
    assert lg.learners[2].trainer.shared_policy is True  # forced for a league member
    before = {l.id: _weights(l.trainer) for l in lg.learners}
    res = lg.run(handle_signals=False, quiet=True)
    assert res.stop_reason == "budget reached"
    for l in lg.learners:
        after = l.trainer.model.state_dict()
        assert any(not torch.equal(before[l.id][k], after[k]) for k in after), l.id
        assert l.last_metrics or l.decisions
    assert all(lg.ratings.get(l.id).games > 0 for l in lg.learners)
    for s in lg.snapshots.values():  # every snapshot reloads as a playable agent
        assert build_agent(f"ckpt:{s.path}") is not None


def test_onpolicy_learner_keeps_separate_memory_per_game_and_seat_and_resets_it():
    lg = PopulationLeague(onpolicy_cfg())
    ppo = lg.learners[0].trainer
    # Step until the PPO learner has acted somewhere (depends on the deals).
    for _ in range(400):
        lg.runner.step_many(lg._policy_fns, lg._emits)
        if ppo._lg_h:
            break
    keys = set(ppo._lg_h)
    assert keys and all(lg.lineups[env][seat] == "ppo" for env, seat in keys)
    env, seat = next(iter(keys))
    ppo.on_episode_start(env, [seat])
    assert (env, seat) not in ppo._lg_h


def test_onpolicy_transitions_carry_final_results_and_per_seat_trajectories():
    lg = PopulationLeague(onpolicy_cfg())
    ppo = lg.learners[0].trainer
    ppo.begin_collect()
    for _ in range(200):
        lg.runner.step_many(lg._policy_fns, lg._emits)
    trs = ppo.buffer.transitions
    assert trs and any(t.done for t in trs)
    assert all(t.privileged is not None and t.belief_target is not None for t in trs)
    # env_idx identifies one (game, seat) trajectory.
    assert {t.env_idx for t in trs} <= {e * 4 + s for e in range(4) for s in range(4)}
    metrics = ppo.end_collect()
    assert metrics["loss"] != 0.0


def test_league_resumes_onpolicy_learners_with_their_optimizer_state(tmp_path):
    out = str(tmp_path / "lg")
    lg = PopulationLeague(onpolicy_cfg(), out_dir=out)
    lg.run(max_rounds=3, handle_signals=False, quiet=True)
    again = PopulationLeague(onpolicy_cfg(), out_dir=out, resume=True)
    for a, b in zip(lg.learners, again.learners):
        wa, wb = a.trainer.model.state_dict(), b.trainer.model.state_dict()
        assert all(torch.equal(wa[k], wb[k]) for k in wa)
        sa = a.trainer.optimizer.state_dict()["state"]
        sb = b.trainer.optimizer.state_dict()["state"]
        assert sa.keys() == sb.keys() and sa
    again.run(max_rounds=1, handle_signals=False, quiet=True)
    assert again.round == 4


def test_ppo_trains_token_models_in_self_play():
    """Regression: TokensBatch had no index_select, so PPO with any token model crashed."""
    from icecream_rl.experiments.pipeline import build_run

    c = {"name": "t", "seed": 1, "rules": {"num_players": 2}, "algo": {"name": "ppo", "num_envs": 2, "rollout_steps": 4},
         "model": {"name": "deepsets_gru", "d_model": 16, "d_rnn": 16}}
    metrics = build_run(c, max_steps=100).trainer.train_step()
    assert "loss" in metrics
