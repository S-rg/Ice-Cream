"""Swappable network parts, a game defined outside the library, minimax, per-seat checkpoints."""

from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

from piles_game import make_piles
from tabletop_rl.agents import build_agent
from tabletop_rl.algos import build_trainer
from tabletop_rl.arena import evaluate, exploitability
from tabletop_rl.core.checks import check_game
from tabletop_rl.core.registry import game_factory

PILES3 = game_factory({"id": "piles_game:make_piles", "num_players": 3})


def test_outside_game_conforms():
    check_game(PILES3)
    check_game(lambda: make_piles(num_players=2))


@pytest.mark.parametrize("enc,mem,head,critic", list(itertools.product(
    ["deepsets", "set_transformer", "gnn"], ["none", "gru", "lstm"], ["categorical", "pointer"],
    ["value", "value_vector"])))
def test_every_part_combination_trains(enc, mem, head, critic):
    model = {"encoder": {"type": "dict", "encoders": {"piles": {"type": enc}, "me": {"type": "mlp"}}},
             "memory": {"type": mem},
             "actor": {"head": {"type": head, "key": "piles"} if head == "pointer" else {"type": head}},
             "critic": {"encoder": "shared", "heads": [{"type": critic}]}}
    tr = build_trainer({"name": "ppo", "num_envs": 4, "rollout_steps": 8}, PILES3, seed=0, model=model)
    m = tr.train_step()
    assert np.isfinite(m["loss"])
    evaluate(PILES3, [tr.eval_agents()[0], "random", "random"], deals=1)


@pytest.mark.parametrize("model", [
    {},  # auto encoder for every part of a Dict observation
    {"critic": {"encoder": {"type": "auto"}, "heads": [{"type": "value"}]}},  # separate critic network
    {"critic": {"encoder": "shared", "heads": [{"type": "value"}, {"type": "q"}]}},
])
def test_other_layouts(model):
    tr = build_trainer({"name": "ppo", "num_envs": 4, "rollout_steps": 8}, PILES3, seed=0, model=model)
    assert np.isfinite(tr.train_step()["loss"])


def test_cnn_with_memory_on_a_board():
    tr = build_trainer({"name": "ppo", "num_envs": 4, "rollout_steps": 8}, game_factory("connect_four"), seed=0,
                       model={"encoder": {"type": "cnn", "res_blocks": 1, "channels": 8}, "memory": {"type": "lstm"}})
    assert np.isfinite(tr.train_step()["loss"])


@pytest.mark.parametrize("algo", ["dqn", "nfsp", "qpg", "dmc"])
def test_per_seat_checkpoint_loads_as_one_agent(tmp_path, algo):
    tr = build_trainer({"name": algo, "num_envs": 4}, PILES3, seed=0)
    tr.train_step()
    path = str(tmp_path / "x.pt")
    tr.save_checkpoint(path)
    evaluate(PILES3, [build_agent(f"ckpt:{path}"), "random", "random"], deals=2)


def test_exploitability_refuses_chance_hidden_in_reset():
    with pytest.raises(ValueError, match="explicit chance"):
        exploitability(lambda: make_piles(num_players=2), {})


def test_minimax_is_perfect_on_tictactoe():
    ttt = game_factory("tictactoe")
    r = evaluate(ttt, ["minimax", "minimax"], deals=4)
    assert np.allclose(r.win_rate, 0.5)  # perfect play draws
    r = evaluate(ttt, ["minimax", "random"], deals=20)
    assert r.mean_return[0] > 0.7 and r.mean_return[1] < 0  # never loses to random
    evaluate(game_factory("connect_four"), ["minimax:depth=2", "random"], deals=2)


@pytest.mark.parametrize("memory,solves", [("none", False), ("gru", True)])
def test_recurrent_ppo_remembers(memory, solves):
    from memory_game import Remember

    tr = build_trainer({"name": "ppo", "num_envs": 16, "rollout_steps": 16, "lr": 1e-3}, Remember, seed=0,
                       model={"encoder": {"type": "mlp", "hidden": [32]}, "memory": {"type": memory}})
    while tr.total_steps < 40_000:
        tr.train_step()
    ret = float(evaluate(Remember, [tr.eval_agents()[0]], deals=100).mean_return[0])
    assert (ret > 0.9) if solves else (abs(ret) < 0.4)  # without memory the bit is a coin flip
