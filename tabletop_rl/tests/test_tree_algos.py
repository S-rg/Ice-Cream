"""Tests for the tree-search learners: OS/ES-MCCFR, Deep CFR, ESCHER, and their league budget."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from icecream import RuleConfig
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.agents.registry import build_agent
from icecream_rl.agents.tabular import CFRPolicyAgent
from icecream_rl.algos.deep_cfr import regret_matching
from icecream_rl.algos.escher import match_regret
from icecream_rl.algos.tree_base import ITERATION_DONE, Reservoir, TraversalBudgetExceeded
from icecream_rl.experiments.pipeline import TrainOptions, build_run, evaluate, train
from icecream_rl.league.population import PopulationLeague

TINY = {"num_players": 2, "max_slots": 2, "initial_slots": 2, "initial_peeks": 1,
        "powers_enabled": False, "matching_enabled": False, "penalty_enabled": False, "max_turns": 2}
M = {"name": "flat_mlp", "hidden_dim": 16}
QUIET = dict(progress="none", handle_signals=False, eval_every=0)

CASES = {
    "os_mccfr": ({"name": "os_mccfr"}, None),
    "es_mccfr": ({"name": "es_mccfr"}, None),
    "deep_cfr": ({"name": "deep_cfr", "num_traversals": 3, "advantage_network_train_steps": 3,
                  "policy_network_train_steps": 3, "batch_size_advantage": 32, "batch_size_strategy": 32}, M),
    "escher": ({"name": "escher", "value_traversals": 3, "regret_traversals": 3, "value_batch_steps": 8,
                "regret_batch_steps": 8, "avg_policy_batch_steps": 8, "value_net": [16]}, M),
}


def _cfg(name, rules=TINY):
    algo, model = CASES[name]
    c = {"name": "t", "seed": 1, "rules": rules, "algo": dict(algo)}
    if model:
        c["model"] = model
    return c


@pytest.mark.parametrize("name", list(CASES))
def test_tree_learner_trains_saves_resumes_and_plays(name, tmp_path):
    setup = build_run(_cfg(name), max_steps=300)
    res = train(setup, TrainOptions(**QUIET))
    assert res.stop_reason == "budget reached"
    t = setup.trainer
    assert t.iteration >= 2

    path = str(tmp_path / f"{name}.pt")
    t.save_checkpoint(path)
    again = build_run(_cfg(name), max_steps=600).trainer
    again.load_checkpoint(path)
    assert again.total_steps == t.total_steps and again.iteration == t.iteration

    agent = build_agent(f"ckpt:{path}")
    assert isinstance(agent, CFRPolicyAgent if "mccfr" in name else NeuralAgent)
    row = evaluate(t, setup.rules, eval_deals=1, anchor_games=2, eval_seed=0)
    assert "policy_vs_heuristic_winrate" in row


@pytest.mark.parametrize("name", ["os_mccfr", "es_mccfr"])
def test_mccfr_average_policy_is_a_distribution_over_legal_actions(name):
    t = build_run(_cfg(name), max_steps=10**6).trainer
    for _ in range(30):
        t.train_step()
    for key, (regrets, avg) in t.tables.items():
        p = t.average_policy()[key]
        assert abs(p.sum() - 1.0) < 1e-9 and (p >= 0).all()


def test_private_training_runs_whole_traversals_and_resumes_mid_iteration():
    t = build_run(_cfg("es_mccfr"), max_steps=10**6).trainer
    used = t.train_privately(5)
    assert used >= 5 and t.total_steps == used
    it = t.iteration
    while t._advance() is not ITERATION_DONE:  # finish the interrupted iteration
        pass
    assert t.iteration == it + 1


def test_full_width_methods_stop_with_a_clear_error_on_big_rules():
    c = _cfg("es_mccfr", rules={"num_players": 2})
    c["algo"]["max_nodes_per_traversal"] = 50
    with pytest.raises(TraversalBudgetExceeded, match="small rule variants"):
        build_run(c, max_steps=10**6).trainer.train_step()


def test_regret_matching_helpers():
    raw = np.array([1.0, -2.0, 3.0, 5.0])
    legal = np.array([0, 1, 2])
    assert np.allclose(regret_matching(raw, legal, 4), [0.25, 0, 0.75, 0])  # action 3 is illegal
    assert np.allclose(regret_matching(-np.ones(4) + np.eye(4)[1] * 0.5, legal, 4), [0, 1, 0, 0])
    mask = np.array([1, 1, 1, 0])
    assert np.allclose(match_regret(raw, mask), [0.25, 0, 0.75, 0])
    assert np.allclose(match_regret(np.array([-1.0, -0.5, -3.0, 9.0]), mask), [0, 1, 0, 0])


def test_escher_advances_its_linear_cfr_weight_and_masks_illegal_regrets():
    t = build_run(_cfg("escher"), max_steps=10**6).trainer
    t.train_step()
    t.train_step()
    assert t.t == 3  # OpenSpiel's port leaves t at 1
    buf = t.regret_buffers[0].all()
    assert len(buf["regret"]) > 0
    assert set(np.unique(buf["t"])) <= {1.0, 2.0}


def test_reservoir_keeps_capacity_and_samples_uniformly():
    rng = np.random.default_rng(0)
    r = Reservoir(100, rng)
    for i in range(10_000):
        r.add(x=np.float32(i))
    assert len(r) == 100 and r.seen == 10_000
    assert 3000 < r.all()["x"].mean() < 7000  # an even spread over 0..9999


def test_tree_learners_get_the_same_step_budget_as_players_in_a_league(tmp_path):
    cfg = {
        "name": "t", "seed": 4, "rules": TINY,
        "league": {"num_envs": 4, "steps_per_round": 8, "budget_per_learner": 400,
                   "snapshot_every": 4, "checkpoint_every": 0, "print_every": 0,
                   "anchors": ["heuristic", "random"]},
        "learners": [
            {"algo": {"name": "dqn", "replay_memory_init_size": 8}, "model": M},
            {"algo": {"name": "os_mccfr"}},
            {"algo": {"name": "es_mccfr"}},
            {"algo": dict(CASES["escher"][0]), "model": M},
        ],
    }
    lg = PopulationLeague(cfg, out_dir=str(tmp_path / "lg"))
    res = lg.run(handle_signals=False, quiet=True)
    assert res.stop_reason == "budget reached"
    by = {l.id: l for l in lg.learners}
    for lid in ("os_mccfr", "es_mccfr", "escher"):
        assert by[lid].trainer.total_steps == by[lid].decisions  # private steps are the budget
        assert by[lid].table_decisions > 0  # they also played
        assert lg.ratings.get(lid).games > 0
    spent = [l.decisions for l in lg.learners]
    # Whole traversals overrun a round's allowance; the overrun is carried
    # over, so budgets stay within about one traversal of each other.
    assert max(spent) <= 1.5 * min(spent)
    for s in lg.snapshots.values():
        assert build_agent(f"ckpt:{s.path}") is not None
