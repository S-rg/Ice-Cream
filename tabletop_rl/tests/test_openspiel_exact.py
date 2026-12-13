"""The pyspiel game, the compiled tree, exact CFR trainers and exploitability."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from icecream import ActionLayout

pyspiel = pytest.importorskip("pyspiel")

from icecream.adapters.openspiel import TreeTooLarge, compile_game, load_game  # noqa: E402
from icecream_rl.agents.registry import build_agent  # noqa: E402
from icecream_rl.agents.tabular import CFRPolicyAgent  # noqa: E402
from icecream_rl.arena.exploitability import MICRO_RULES, nash_conv  # noqa: E402
from icecream_rl.experiments.pipeline import build_run  # noqa: E402
from icecream_rl.league.population import PopulationLeague  # noqa: E402

N = ActionLayout(2, 1).total_actions
RULES = {f.name: getattr(MICRO_RULES, f.name) for f in dataclasses.fields(MICRO_RULES)}


def _trainer(name, **algo):
    return build_run({"name": "t", "seed": 0, "rules": RULES, "algo": {"name": name, **algo}},
                     max_steps=10**9).trainer


def test_python_game_passes_openspiel_checks_and_registers():
    game = load_game(MICRO_RULES)
    pyspiel.random_sim_test(game, num_sims=10, serialize=False, verbose=False)
    loaded = pyspiel.load_game("python_icecream(max_slots=1,initial_slots=1,max_turns=1,"
                               "powers_enabled=False,penalty_enabled=False)")
    assert loaded.num_players() == 2
    s = game.new_initial_state()
    assert s.is_chance_node() and sum(p for _, p in s.chance_outcomes()) == pytest.approx(1.0)
    while s.is_chance_node():
        s.apply_action(s.chance_outcomes()[0][0])
    first = s.information_state_string()
    s.apply_action(s.legal_actions()[0])
    assert s.information_state_string(0).startswith(first.split(";")[0])  # remembers its past


def test_compiled_tree_matches_the_python_game():
    cg = compile_game(MICRO_RULES)
    py = load_game(MICRO_RULES)
    from open_spiel.python import policy
    from open_spiel.python.algorithms import exploitability

    uniform = cg.tabular_policy(lambda e: np.ones(N))
    assert pyspiel.nash_conv(cg.game, uniform) == pytest.approx(
        exploitability.nash_conv(py, policy.UniformRandomPolicy(py)), abs=1e-9)

    def walk(s):  # the compiled ids line up with this library's actions
        if s.is_terminal():
            return
        if s.is_chance_node():
            for a, _ in s.chance_outcomes()[:3]:
                walk(s.child(a))
            return
        e = cg.infosets[s.information_state_string()]
        assert s.legal_actions() == e.efg_actions
        assert [s.action_to_string(a) for a in s.legal_actions()] == [f"a{a}" for a in e.actions]
        for a in s.legal_actions():
            walk(s.child(a))

    walk(cg.game.new_initial_state())


def test_big_trees_stop_with_a_clear_error():
    with pytest.raises(TreeTooLarge, match="tiny rule variants"):
        compile_game(dataclasses.replace(MICRO_RULES, max_turns=3), max_nodes=10_000)


@pytest.mark.parametrize("name", ["cfr_full", "cfr_plus", "dcfr"])
def test_exact_cfr_nash_conv_falls(name):
    t = _trainer(name, nash_conv_every=5)
    t.train_step()
    first = t.nash_conv()
    for _ in range(19):
        m = t.train_step()
    assert m["nash_conv"] < first / 4
    assert t.total_steps == 20 * 2 * t.compiled.num_nodes


def test_exact_cfr_checkpoint_resumes_exactly_and_plays(tmp_path):
    a = _trainer("cfr_plus", nash_conv_every=0)
    for _ in range(4):
        a.train_step()
    path = str(tmp_path / "c.pt")
    a.save_checkpoint(path)
    b = _trainer("cfr_plus", nash_conv_every=0)
    b.load_checkpoint(path)
    assert b.iteration == 4
    for t in (a, b):
        t.train_step()
    pa, pb = a.average_policy(), b.average_policy()
    assert pa.keys() == pb.keys() and all(np.allclose(pa[k], pb[k]) for k in pa)

    agent = build_agent(f"ckpt:{path}")
    assert isinstance(agent, CFRPolicyAgent)
    assert nash_conv(agent, MICRO_RULES).nash_conv == pytest.approx(
        nash_conv(a.policy_agent(True), MICRO_RULES).nash_conv, rel=0.5)


def test_exploitability_ranks_agents():
    uniform = nash_conv(CFRPolicyAgent({}, N), MICRO_RULES)
    t = _trainer("dcfr", nash_conv_every=0)
    for _ in range(30):
        t.train_step()
    solved = nash_conv(t.policy_agent(True), MICRO_RULES)
    heuristic = nash_conv(build_agent("heuristic"), MICRO_RULES)
    assert solved.nash_conv < 1e-3 < heuristic.nash_conv < uniform.nash_conv
    assert uniform.exploitability == pytest.approx(uniform.nash_conv / 2)


def test_exact_cfr_learner_plays_in_a_league(tmp_path):
    cfg = {
        "name": "t", "seed": 2, "rules": RULES,
        "league": {"num_envs": 4, "steps_per_round": 8, "budget_per_learner": 100_000,
                   "snapshot_every": 0, "checkpoint_every": 0, "print_every": 0},
        "learners": [
            {"algo": {"name": "dqn", "replay_memory_init_size": 8},
             "model": {"name": "flat_mlp", "hidden_dim": 16}},
            {"algo": {"name": "cfr_plus", "nash_conv_every": 0}},
        ],
    }
    lg = PopulationLeague(cfg, out_dir=str(tmp_path / "lg"))
    lg.run(max_rounds=3, handle_signals=False, quiet=True)
    by = {l.id: l for l in lg.learners}
    assert by["cfr_plus"].trainer.iteration >= 1
    assert lg.ratings.get("cfr_plus").games > 0
