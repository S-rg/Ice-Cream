"""League replays, the HTML report, and learners in their own processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from icecream import Game
from icecream.replay import load_replay
from icecream_rl.agents.registry import build_agent
from icecream_rl.league.population import PopulationLeague
from icecream_rl.league.remote import RemoteLearner, RemoteLearnerError
from icecream_rl.league.report import build_report_data, write_report

M = {"name": "flat_mlp", "hidden_dim": 16}
TINY = {"num_players": 2, "max_slots": 2, "initial_slots": 2, "initial_peeks": 1,
        "powers_enabled": False, "matching_enabled": False, "penalty_enabled": False, "max_turns": 2}
ESCHER = {"name": "escher", "value_traversals": 2, "regret_traversals": 2, "value_batch_steps": 4,
          "regret_batch_steps": 4, "avg_policy_batch_steps": 4, "value_net": [8]}


def _league(tmp_path, parallel=False, rules=None, learners=None, **league):
    cfg = {
        "name": "t", "seed": 3, "rules": rules or {"num_players": 3},
        "league": {"num_envs": 6, "steps_per_round": 12, "budget_per_learner": 10**6, "snapshot_every": 3,
                   "checkpoint_every": 0, "print_every": 0, "replay_every": 4, "max_replays": 5,
                   "report_every": 0, "parallel": parallel, **league},
        "learners": learners or [{"algo": {"name": "dqn", "replay_memory_init_size": 8}, "model": M},
                                 {"algo": {"name": "tabular_q"}}],
    }
    return PopulationLeague(cfg, out_dir=str(tmp_path / "lg")), cfg


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("played")
    lg, _ = _league(tmp)
    lg.run(max_rounds=12, handle_signals=False, quiet=True)
    return lg, str(tmp / "lg")


def test_league_replays_reproduce_their_games_and_are_pruned(played):
    lg, out = played
    files = sorted(os.listdir(os.path.join(out, "replays")))
    assert len(files) == 5  # max_replays
    for f in files:
        saved = load_replay(os.path.join(out, "replays", f))
        g = Game(saved.rules)
        g.reset(saved.seed)
        for _, a in saved.actions:
            g.step(a)
        assert g.is_terminal and [float(s) for s in g.returns()] == saved.metadata["scores"]
        assert sorted(saved.player_names) == sorted(set(saved.player_names))  # distinct members
        assert saved.metadata["game"] % 4 == 0


def test_report_data_is_consistent(played):
    lg, out = played
    d = build_report_data(out, recent_games=50)
    assert d["learners"] == ["dqn", "tabular_q"] and d["games"] == lg.games
    n = len(d["members"])
    for key in ("all", "recent"):
        m = d["matrix"][key]
        for i in range(n):
            assert m[i][i] is None
            for j in range(n):
                if m[i][j] is not None:  # each pairing is one finishing order: shares sum to 1
                    assert m[j][i][1] == m[i][j][1]
                    assert m[i][j][0] + m[j][i][0] == pytest.approx(1.0, abs=1e-3)
    assert set(d["rewards"]) == {"dqn", "tabular_q"}
    assert all(p[1] for p in d["ratings"]["heuristic"])
    assert {r["member"] for r in d["board"]} >= {"dqn", "tabular_q", "heuristic", "random"}
    assert d["replays"] and set(d["past"]) <= {"dqn", "tabular_q"}


def test_report_page_and_command(played):
    _, out = played
    path = write_report(out)
    page = open(path, encoding="utf-8").read()
    assert "<title>t league</title>" in page and "Win matrix" in page
    data = json.loads(page.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert data["name"] == "t"
    res = subprocess.run([sys.executable, "-m", "icecream_rl.experiments.run", "league-report", out,
                          "--out", os.path.join(out, "r2.html")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert os.path.exists(os.path.join(out, "r2.html"))


def test_parallel_league_trains_every_kind_of_learner_and_resumes(tmp_path):
    learners = [
        {"algo": {"name": "dqn", "replay_memory_init_size": 8}, "model": M},
        {"algo": {"name": "ppo"}, "model": M},
        {"algo": ESCHER, "model": M},  # plays from a copy in the league process
        {"algo": {"name": "os_mccfr"}},  # plays through its worker
    ]
    lg, cfg = _league(tmp_path, parallel=True, rules=TINY, learners=learners)
    try:
        assert all(isinstance(l.trainer, RemoteLearner) for l in lg.learners)
        res = lg.run(max_rounds=8, handle_signals=False, quiet=True)
        assert res.rounds == 8
        by = {l.id: l for l in lg.learners}
        for lid in ("dqn", "ppo"):
            assert by[lid].decisions > 0 and by[lid].trainer.total_steps == by[lid].decisions
        for lid in ("escher", "os_mccfr"):  # private work, counted once collected at save
            assert by[lid].decisions == by[lid].trainer.total_steps > 0
            assert by[lid].table_decisions > 0
        assert all(lg.ratings.get(l.id).games > 0 for l in lg.learners)
        assert lg.snapshots and all(build_agent(f"ckpt:{s.path}") is not None for s in lg.snapshots.values())
        decisions = {l.id: l.decisions for l in lg.learners}
    finally:
        lg.close()

    again = PopulationLeague(cfg, out_dir=str(tmp_path / "lg"), resume=True)
    try:
        assert again.round == 8
        assert {l.id: l.decisions for l in again.learners} == decisions
        again.run(max_rounds=2, handle_signals=False, quiet=True)
        assert again.round == 10
    finally:
        again.close()


def test_a_failing_learner_process_reports_its_error(tmp_path):
    with pytest.raises(RemoteLearnerError, match="no_such_option"):
        _league(tmp_path, parallel=True, learners=[
            {"algo": {"name": "dqn", "no_such_option": 1}, "model": M}, {"algo": {"name": "tabular_q"}}])
