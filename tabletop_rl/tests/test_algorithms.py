"""Every algorithm trains, saves, reloads and plays; the CFR family converges on Kuhn poker."""

from __future__ import annotations

import numpy as np
import pytest

import tabletop_rl.core.registry as R
from tabletop_rl.agents import RandomAgent
from tabletop_rl.algos import TRAINER_REGISTRY, build_trainer
from tabletop_rl.arena import evaluate, exploitability

SMALL = {"model": {"encoder": {"type": "mlp", "hidden": [32]}}}
TREE = {"cfr", "cfr_plus", "dcfr", "os_mccfr", "es_mccfr", "deep_cfr", "escher", "spiel_cfr", "spiel_cfr_plus",
        "spiel_dcfr"}
CASES = {
    "ppo": dict(SMALL, rollout_steps=16),
    "a2c": dict(SMALL, rollout_steps=16),
    "mappo": dict(SMALL, rollout_steps=16),
    "alphazero": dict(SMALL, simulations=4, batch_size=16, min_replay=16),
    "dqn": dict(SMALL, replay_memory_init_size=50, batch_size=16),
    "boltzmann_dqn": dict(SMALL, replay_memory_init_size=50, batch_size=16, prev_q_update_every=10),
    "dmc": dict(unroll_length=4, batch_size=8, model={"name": "dmc_mlp", "mlp_layers": [32, 32]}),
    "nfsp": dict(SMALL, batch_size=16, min_buffer_size_to_learn=16, anticipatory_param=0.5,
                 q_replay_memory_init_size=50),
    "qpg": dict(SMALL), "rpg": dict(SMALL), "rm": dict(SMALL), "neurd": dict(SMALL),
    "tabular_q": {},
    "imitation": dict(SMALL, teacher="mcts:simulations=8", batch_size=16),
    "cfr": {}, "cfr_plus": {}, "dcfr": {}, "os_mccfr": {}, "es_mccfr": {},
    "deep_cfr": dict(SMALL, num_traversals=5, batch_size_advantage=16, batch_size_strategy=16,
                     advantage_network_train_steps=2, policy_network_train_steps=2),
    "escher": dict(SMALL, value_traversals=5, regret_traversals=5, value_batch_steps=8, regret_batch_steps=8,
                   avg_policy_batch_steps=8),
    "spiel_cfr": dict(nash_conv_every=1), "spiel_cfr_plus": {}, "spiel_dcfr": {},
}


def _kuhn(n: int = 2):
    return lambda: R.make("kuhn_poker", num_players=n)


def test_every_registered_algorithm_has_a_smoke_case():
    assert set(TRAINER_REGISTRY) == set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("players", [2, 3])
def test_train_save_load_play(name, players, tmp_path):
    if name.startswith("spiel"):
        pytest.importorskip("pyspiel")
    mk = _kuhn(players)
    extra = {} if name in TREE else {"num_envs": 4}
    tr = build_trainer({"name": name, **CASES[name]}, mk, seed=0, **extra)
    for _ in range(3):
        metrics = tr.train_step()
    assert tr.total_steps > 0 and all(np.isfinite(v) for v in metrics.values())
    path = str(tmp_path / f"{name}.pt")
    tr.save_checkpoint(path)
    tr2 = build_trainer({"name": name, **CASES[name]}, mk, seed=1, **extra)
    tr2.load_checkpoint(path)
    for a, b in zip(tr.policies(), tr2.policies()):
        assert a["kind"] == b["kind"] and a["name"] == b["name"]
    agent = tr2.eval_agents()[0]
    res = evaluate(mk, [agent] + [RandomAgent() for _ in range(players - 1)], deals=4, seed=0)
    assert res.games > 0


def test_checkpoint_refuses_other_game(tmp_path):
    tr = build_trainer("tabular_q", _kuhn(2), seed=0, num_envs=2)
    tr.train_step()
    path = str(tmp_path / "q.pt")
    tr.save_checkpoint(path)
    other = build_trainer("tabular_q", _kuhn(3), seed=0, num_envs=2)
    with pytest.raises(ValueError, match="spec"):
        other.load_checkpoint(path)


def test_exploitability_reference_values():
    # OpenSpiel: uniform Kuhn exploitability 0.4583, uniform Leduc NashConv 4.7472
    assert exploitability(_kuhn(2), {}).exploitability == pytest.approx(0.458333, abs=1e-5)
    assert exploitability(lambda: R.make("leduc_poker"), {}).nash_conv == pytest.approx(4.747222, abs=1e-5)


@pytest.mark.parametrize("name", ["cfr_plus", "dcfr"])
def test_cfr_variants_solve_kuhn(name):
    tr = build_trainer(name, _kuhn(2), seed=0)
    for _ in range(300):
        tr.train_step()
    r = exploitability(_kuhn(2), tr.average_policy())
    assert r.exploitability < 0.01
    assert r.on_policy_values[0] == pytest.approx(-1 / 18, abs=2e-3)


def test_vanilla_cfr_converges_on_kuhn():
    tr = build_trainer("cfr", _kuhn(2), seed=0)
    for _ in range(500):
        tr.train_step()
    assert exploitability(_kuhn(2), tr.average_policy()).exploitability < 0.01


def test_spiel_and_native_cfr_plus_agree():
    pytest.importorskip("pyspiel")
    mk = _kuhn(2)
    native, spiel = build_trainer("cfr_plus", mk, seed=0), build_trainer("spiel_cfr_plus", mk, nash_conv_every=0)
    for _ in range(50):
        native.train_step()
        spiel.train_step()
    a = exploitability(mk, native.average_policy()).exploitability
    b = exploitability(mk, spiel.average_policy()).exploitability
    assert a == pytest.approx(b, rel=0.05, abs=1e-4)


@pytest.mark.parametrize("name,steps", [("os_mccfr", 3000), ("es_mccfr", 1000)])
def test_mccfr_exploitability_falls(name, steps):
    mk = _kuhn(2)
    tr = build_trainer(name, mk, seed=0)
    start = exploitability(mk, tr.average_policy()).exploitability
    for _ in range(steps):
        tr.train_step()
    assert exploitability(mk, tr.average_policy()).exploitability < min(0.1, start / 3)


def test_deep_cfr_exploitability_falls():
    import torch

    torch.manual_seed(0)
    mk = _kuhn(2)
    tr = build_trainer({"name": "deep_cfr", "model": {"encoder": {"type": "mlp", "hidden": [64, 64]}},
                        "num_traversals": 40, "batch_size_advantage": 256, "batch_size_strategy": 256,
                        "learning_rate": 1e-3}, mk, seed=0)
    start = exploitability(mk, tr.eval_agents()[0]).exploitability
    for _ in range(20):
        tr.train_step()
    assert exploitability(mk, tr.eval_agents()[0]).exploitability < start / 3


@pytest.mark.slow
def test_nfsp_exploitability_falls():
    import torch

    torch.manual_seed(0)
    mk = _kuhn(2)
    tr = build_trainer({"name": "nfsp", "model": {"encoder": {"type": "mlp", "hidden": [64]}},
                        "q_replay_memory_init_size": 1000, "batch_size": 128, "min_buffer_size_to_learn": 1000,
                        "rl_learning_rate": 0.01, "sl_learning_rate": 0.01, "q_update_target_every": 300,
                        "q_epsilon_decay_steps": 10**7, "q_replay_memory_size": 200_000,
                        "reservoir_buffer_capacity": 2_000_000, "train_every": 4, "q_train_every": 4},
                       mk, seed=0, num_envs=16)
    start = exploitability(mk, tr.eval_agents()[0]).exploitability
    while tr.total_steps < 250_000:
        tr.train_step()
    assert exploitability(mk, tr.eval_agents()[0]).exploitability < start * 0.6
