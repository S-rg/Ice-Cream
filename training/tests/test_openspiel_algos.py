"""Tests for the algorithms adapted from OpenSpiel: QPG, RPG, RMPG, NeuRD, Boltzmann DQN."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from icecream_rl.agents.registry import build_agent
from icecream_rl.algos.boltzmann_dqn import BoltzmannQAgent, boltzmann_probs
from icecream_rl.algos.policy_gradient import pg_policy_loss
from icecream_rl.experiments.pipeline import TrainOptions, build_run, evaluate, train
from icecream_rl.experiments.store import default_temperature
from icecream_rl.league.population import PopulationLeague

SMALL = {"name": "flat_mlp", "hidden_dim": 16}
QUIET = dict(progress="none", handle_signals=False, eval_every=0)


# --------------------------------------------- losses vs OpenSpiel's formulas
# With every action legal and no entropy term, the masked losses must equal
# OpenSpiel's rl_losses exactly. These are those functions, transcribed.

def _os_advantages(logits, q, use_relu=False, neurd=False):
    policy = F.softmax(logits, dim=1)
    q = q.detach()
    baseline = torch.sum(policy * q, dim=1)
    adv = q - baseline.unsqueeze(1)
    if use_relu:
        adv = F.relu(adv)
    if neurd:
        y = logits - logits.mean(-1, keepdim=True)
        can_dec, can_inc = y.gt(-2.0).float(), y.lt(2.0).float()
        adv = can_dec * adv.clamp(max=0.0) + can_inc * adv.clamp(min=0.0)
        return torch.sum(-y * adv.detach(), dim=1)
    return torch.sum(-policy * adv.detach(), dim=1)


def _os_loss(name, logits, q):
    if name == "qpg":
        return _os_advantages(logits, q).mean()
    if name == "rm":
        return _os_advantages(logits, q, use_relu=True).mean()
    if name == "neurd":
        return _os_advantages(logits, q, neurd=True).mean()
    policy = F.softmax(logits, dim=1)
    baseline = torch.sum(policy * q.detach(), dim=1)
    return torch.sum(F.relu(q.detach() - baseline.unsqueeze(1)), dim=1).mean()


@pytest.mark.parametrize("name", ["qpg", "rpg", "rm", "neurd"])
def test_losses_match_openspiel_when_every_action_is_legal(name):
    g = torch.Generator().manual_seed(0)
    logits = (torch.randn(6, 5, generator=g) * 3).requires_grad_(True)
    q = torch.randn(6, 5, generator=g)
    ours = pg_policy_loss(name, logits, q, torch.ones(6, 5), entropy_cost=0.0)
    ref = _os_loss(name, logits, q)
    assert ours.item() == pytest.approx(ref.item(), abs=1e-6)
    g1, = torch.autograd.grad(ours, logits)
    g2, = torch.autograd.grad(ref, logits)
    assert torch.allclose(g1, g2, atol=1e-6)


@pytest.mark.parametrize("name", ["qpg", "rpg", "rm", "neurd"])
def test_illegal_actions_get_no_gradient_and_do_not_change_the_loss(name):
    g = torch.Generator().manual_seed(1)
    legal = torch.tensor([[1, 1, 0, 1, 0], [0, 1, 1, 1, 1]], dtype=torch.float32)
    raw = torch.randn(2, 5, generator=g)
    q = torch.randn(2, 5, generator=g)
    logits = raw.masked_fill(legal == 0, -1e9).requires_grad_(True)
    loss = pg_policy_loss(name, logits, q, legal, entropy_cost=0.01)
    grad, = torch.autograd.grad(loss, logits)
    assert torch.all(grad[legal == 0] == 0)
    q2 = q.clone()
    q2[legal == 0] = 1e3  # garbage Q on illegal actions must not matter
    loss2 = pg_policy_loss(name, logits.detach(), q2, legal, entropy_cost=0.01)
    assert loss2.item() == pytest.approx(loss.item(), abs=1e-5)


def test_entropy_is_a_bonus():
    logits = torch.zeros(1, 4)
    q = torch.zeros(1, 4)
    legal = torch.ones(1, 4)
    assert pg_policy_loss("qpg", logits, q, legal, 0.1).item() < 0.0


# ----------------------------------------------------------- Boltzmann DQN


def test_boltzmann_policy_matches_openspiel_and_never_picks_illegal_actions():
    q = torch.tensor([[1.0, 2.0, 0.5, -1.0]])
    q_prev = torch.tensor([[0.0, 1.0, 3.0, 0.0]])
    legal = torch.tensor([[True, True, False, True]])
    eta = 0.5
    probs = boltzmann_probs(q, q_prev, legal, eta)[0]
    prev = F.softmax((q_prev / eta).masked_fill(~legal, float("-inf")), dim=-1)[0]
    expect = torch.zeros(4)
    lg = legal[0]
    expect[lg] = F.softmax((prev * q[0] / eta)[lg], dim=-1)
    assert torch.allclose(probs, expect, atol=1e-6)
    assert probs[2] == 0.0


# ------------------------------------------------- training and checkpoints


def _cfg(name, **algo):
    a = {"name": name, "num_envs": 2, "rollout_steps": 16, **algo}
    return {"name": "t", "seed": 1, "rules": {"num_players": 2, "max_slots": 4}, "algo": a, "model": SMALL}


CASES = {
    "qpg": _cfg("qpg", batch_size=8, num_critic_before_pi=1),
    "rpg": _cfg("rpg", batch_size=8, num_critic_before_pi=1, optimizer_str="adam"),
    "rm": _cfg("rm", batch_size=8, num_critic_before_pi=1),
    "neurd": _cfg("neurd", batch_size=8, num_critic_before_pi=1, critic_model={"name": "flat_mlp", "hidden_dim": 8}),
    "boltzmann_dqn": _cfg("boltzmann_dqn", replay_memory_init_size=8, prev_q_update_every=4, eta=0.5),
}


@pytest.mark.parametrize("name", list(CASES))
def test_trainer_learns_saves_resumes_and_plays(name, tmp_path):
    c = CASES[name]
    setup = build_run(c, max_steps=400)
    before = {k: v.clone() for k, v in setup.trainer.models[0].state_dict().items()}
    res = train(setup, TrainOptions(**QUIET))
    assert res.stop_reason == "budget reached"
    after = setup.trainer.models[0].state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in after)

    path = str(tmp_path / f"{name}.pt")
    setup.trainer.save_checkpoint(path)
    resumed = build_run(c, max_steps=800)
    resumed.trainer.load_checkpoint(path)
    assert resumed.trainer.total_steps == setup.trainer.total_steps
    agent = build_agent(f"ckpt:{path}")
    if name == "boltzmann_dqn":
        assert isinstance(agent, BoltzmannQAgent)
        assert agent.eta == 0.5
    else:
        assert default_temperature(name) == 1.0
    row = evaluate(setup.trainer, setup.rules, eval_deals=1, anchor_games=2, eval_seed=0)
    assert any(k.endswith("vs_heuristic_winrate") for k in row)


def test_boltzmann_refreshes_its_previous_network():
    t = build_run(CASES["boltzmann_dqn"], max_steps=10**5).trainer
    first = {k: v.clone() for k, v in t.prev_models[0].state_dict().items()}
    for _ in range(10):
        t.train_step()
    assert t._prev_marks[0] > 0
    now = t.prev_models[0].state_dict()
    assert any(not torch.equal(first[k], now[k]) for k in now)


def test_openspiel_learners_play_in_the_population_league(tmp_path):
    cfg = {
        "name": "t", "seed": 2, "rules": {"num_players": 4},
        "league": {"num_envs": 4, "steps_per_round": 8, "budget_per_learner": 300,
                   "snapshot_every": 3, "checkpoint_every": 0, "print_every": 0},
        "learners": [
            {"algo": {"name": "qpg", "batch_size": 8, "num_critic_before_pi": 1}, "model": SMALL},
            {"algo": {"name": "neurd", "batch_size": 8, "num_critic_before_pi": 1}, "model": SMALL},
            {"algo": {"name": "rpg", "batch_size": 8}, "model": SMALL},
            {"algo": {"name": "boltzmann_dqn", "replay_memory_init_size": 8}, "model": SMALL},
        ],
    }
    lg = PopulationLeague(cfg, out_dir=str(tmp_path / "lg"))
    res = lg.run(handle_signals=False, quiet=True)
    assert res.stop_reason == "budget reached"
    assert [l.id for l in lg.learners] == ["qpg", "neurd", "rpg", "boltzmann_dqn"]
    assert all(lg.ratings.get(l.id).games > 0 for l in lg.learners)
    for s in lg.snapshots.values():
        assert build_agent(f"ckpt:{s.path}") is not None
