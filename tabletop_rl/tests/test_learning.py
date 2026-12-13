"""Learning targets (slow: minutes each). Run with ``pytest -m slow``."""

from __future__ import annotations

import os

import numpy as np
import pytest

from tabletop_rl.agents import build_agent
from tabletop_rl.arena import evaluate
from tabletop_rl.core.registry import game_factory
from tabletop_rl.experiments.pipeline import build_run
from tabletop_rl.experiments.store import load_config

import tabletop_rl.experiments

CONFIGS = os.path.join(os.path.dirname(tabletop_rl.experiments.__file__), "configs")
TTT = game_factory("tictactoe")

pytestmark = pytest.mark.slow


def _train(name):
    cfg = load_config(os.path.join(CONFIGS, name))
    tr = build_run(cfg).trainer
    while tr.total_steps < cfg["max_steps"]:
        tr.train_step()
    return tr


@pytest.mark.parametrize("config", ["ppo_tictactoe.yaml", "a2c_tictactoe.yaml"])
def test_actor_critic_beats_random_at_tictactoe(config):
    agent = _train(config).eval_agents()[0]
    agent.temperature = 0
    assert evaluate(TTT, [agent, "random"], deals=300, seed=1).win_rate[0] > 0.9


def test_alphazero_never_loses_to_minimax(tmp_path):
    tr = _train("alphazero_tictactoe.yaml")
    path = str(tmp_path / "az.pt")
    tr.save_checkpoint(path)
    az = build_agent({"name": "mcts", "simulations": 64, "net": f"ckpt:{path}"})
    r = evaluate(TTT, [az, "minimax"], deals=50)
    assert r.mean_return[0] >= -1e-9  # draws or better


def test_mappo_beats_random_at_three_player_kuhn():
    from tabletop_rl.algos import build_trainer

    mk = game_factory({"id": "kuhn_poker", "num_players": 3})
    tr = build_trainer({"name": "mappo", "lr": 1e-3, "num_envs": 32, "rollout_steps": 16}, mk, seed=0,
                       model={"encoder": {"type": "mlp", "hidden": [64, 64]}})
    while tr.total_steps < 200_000:
        tr.train_step()
    r = evaluate(mk, [tr.eval_agents()[0], "random", "random"], deals=2000, seed=1)
    assert r.mean_return[0] > 0.1


def test_search_over_ppo_beats_raw_ppo_at_connect_four(tmp_path):
    from tabletop_rl.algos import build_trainer

    mk = game_factory("connect_four")
    tr = build_trainer({"name": "ppo", "lr": 5e-4, "num_envs": 32, "rollout_steps": 32}, mk, seed=0,
                       model={"encoder": {"type": "cnn", "channels": 32, "res_blocks": 2}})
    while tr.total_steps < 150_000:
        tr.train_step()
    path = str(tmp_path / "ppo.pt")
    tr.save_checkpoint(path)
    r = evaluate(mk, [build_agent({"name": "mcts", "simulations": 100, "net": f"ckpt:{path}"}),
                      build_agent(f"ckpt:{path}")], deals=30)
    assert r.win_rate[0] > 0.65
