"""Population league: mixed learners, ratings, snapshots, resume and the HTML report."""

from __future__ import annotations

import os

import pytest

from tabletop_rl.opponents.population import PopulationLeague
from tabletop_rl.opponents.report import write_report

SMALL = {"encoder": {"type": "mlp", "hidden": [16]}}


def _cfg(parallel=False, players=2):
    return {"name": "lg", "seed": 0, "game": {"id": "toy_games:KuhnPoker", "num_players": players},
            "league": {"num_envs": 8, "steps_per_round": 8, "budget_per_learner": 10_000, "snapshot_every": 2,
                       "anchors": ["random"], "print_every": 0, "parallel": parallel, "report_every": 0},
            "learners": [{"id": "ppo", "algo": {"name": "ppo", "rollout_steps": 8}, "model": SMALL},
                         {"algo": {"name": "dqn", "replay_memory_init_size": 20, "batch_size": 8}, "model": SMALL},
                         {"algo": "cfr_plus"},
                         {"algo": {"name": "deep_cfr", "num_traversals": 2, "batch_size_advantage": 8,
                                   "batch_size_strategy": 8, "advantage_network_train_steps": 1,
                                   "policy_network_train_steps": 1}, "model": SMALL}]}


@pytest.mark.parametrize("players", [2, 3])
def test_league_runs_resumes_and_reports(tmp_path, players):
    out = str(tmp_path / "lg")
    lg = PopulationLeague(_cfg(players=players), out_dir=out)
    res = lg.run(max_rounds=4, handle_signals=False, quiet=True)
    assert res.games > 0 and lg.snapshots
    ids = {r["member"] for r in res.leaderboard}
    assert {"ppo", "dqn", "cfr_plus", "deep_cfr", "random"} <= ids
    assert all(l.decisions > 0 for l in lg.learners)
    lg2 = PopulationLeague(_cfg(players=players), out_dir=out, resume=True)
    assert lg2.round == 4 and lg2.games == res.games
    lg2.run(max_rounds=1, handle_signals=False, quiet=True)
    assert os.path.exists(write_report(out))


def test_parallel_league(tmp_path):
    lg = PopulationLeague(_cfg(parallel=True), out_dir=str(tmp_path / "p"))
    try:
        res = lg.run(max_rounds=3, handle_signals=False, quiet=True)
    finally:
        lg.close()
    assert res.games > 0 and all(l.decisions > 0 for l in lg.learners)
