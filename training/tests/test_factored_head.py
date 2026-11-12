"""Tests for the factored flat policy head (models/heads/factored.py)."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

from icecream import ActionLayout, RuleConfig
from icecream_rl.algos.ppo import PPOTrainer
from icecream_rl.models.heads.factored import FactoredFlatHead, build_flat_policy_head
from icecream_rl.models.registry import build_model
from icecream_rl.models.zoo.composed import ComposedPolicyNet
from icecream_rl.obs.flat import FLAT_OBS_DIM

CONFIGS = [(2, 4), (3, 5), (4, 6)]


@pytest.mark.parametrize("n,s", CONFIGS)
@pytest.mark.parametrize("rank", [0, 4])
def test_pair_logits_land_on_the_encoded_swap_index(n, s, rank):
    """Each SWAP_PAIR logit equals own + opp (+ u.v) for exactly that pair."""
    torch.manual_seed(0)
    layout = ActionLayout(n, s)
    head = FactoredFlatHead(16, layout, pair_rank=rank)
    h = torch.randn(3, 16)
    logits = head(h)
    assert logits.shape == (3, layout.total_actions)

    z = head.proj(h)
    own = z[:, 6 : 6 + s * head._own_w].reshape(3, s, head._own_w)
    opp = z[:, 6 + s * head._own_w :].reshape(3, n - 1, s, head._opp_w)
    for i in range(s):
        for o in range(n - 1):
            for j in range(s):
                want = own[:, i, 3] + opp[:, o, j, 1]
                if rank:
                    want = want + (own[:, i, 4:] * opp[:, o, j, 2:]).sum(-1) / rank**0.5
                got = logits[:, layout.encode_swap_pair(i, o, j)]
                assert torch.allclose(got, want, atol=1e-5)
    # Single-slot families use their own columns.
    for i in range(s):
        assert torch.allclose(logits[:, layout.encode_replace(i)], own[:, i, 0])
        assert torch.allclose(logits[:, layout.encode_peek_own(i)], own[:, i, 1])
        assert torch.allclose(logits[:, layout.encode_match(i)], own[:, i, 2])
    for o in range(n - 1):
        for j in range(s):
            assert torch.allclose(logits[:, layout.encode_peek_other(o, j)], opp[:, o, j, 0])


def test_factored_head_is_smaller_on_the_swap_block():
    layout = ActionLayout(4, 6)
    assert layout.swap_pair_off + 108 == layout.q_decide_off
    head = FactoredFlatHead(64, layout, pair_rank=0)
    # 6 scalar + 6*4 own + 18*2 opp = 66 outputs, vs 150 for the Linear head.
    assert head.proj.out_features == 66
    assert build_flat_policy_head("flat", 64, layout).out_features == 150
    with pytest.raises(ValueError):
        build_flat_policy_head("bogus", 64, layout)


def test_every_action_gets_gradient():
    layout = ActionLayout(4, 6)
    head = FactoredFlatHead(8, layout)
    h = torch.randn(1, 8, requires_grad=True)
    out = head(h)
    for a in (layout.encode_swap_pair(5, 2, 5), layout.encode_q_keep(), layout.encode_match(0)):
        g = torch.autograd.grad(out[0, a], h, retain_graph=True)[0]
        assert g.abs().sum() > 0


@pytest.mark.parametrize("name", ["flat_mlp", "gru_flat", "lstm_flat"])
@pytest.mark.parametrize("n,s", [(2, 4), (4, 6)])
def test_flat_models_build_and_mask_with_factored_head(name, n, s):
    model = build_model(
        {"name": name, "hidden_dim": 32, "policy_head": "factored"}, num_players=n, max_slots=s
    )
    a = ActionLayout(n, s).total_actions
    mask = torch.zeros((2, a), dtype=torch.bool)
    mask[:, [0, a - 1]] = True
    out = model(torch.zeros(2, FLAT_OBS_DIM), model.initial_state(2), mask)
    assert out.logits.shape == (2, a)
    assert (out.logits[:, 1:-1] < -1e8).all()
    assert (out.logits[:, [0, a - 1]] > -1e8).all()


def test_composed_flat_encoder_with_factored_head():
    model = ComposedPolicyNet(
        encoder={"type": "flat_mlp", "d_model": 32},
        memory={"type": "gru", "hidden": 32},
        heads={"policy": "factored", "pair_rank": 2, "value": "local", "aux": []},
        num_players=3,
        max_slots=4,
    )
    assert isinstance(model.policy_head, FactoredFlatHead)
    a = ActionLayout(3, 4).total_actions
    out = model(torch.zeros(2, FLAT_OBS_DIM), model.initial_state(2), torch.ones(2, a, dtype=torch.bool))
    assert out.logits.shape == (2, a)


def test_ppo_trains_and_reloads_factored_model():
    torch.manual_seed(0)
    model = build_model({"name": "gru_flat", "hidden_dim": 32, "policy_head": "factored"})
    trainer = PPOTrainer(model=model, rules=RuleConfig(), num_envs=4, rollout_steps=16, epochs=1)
    metrics = trainer.train_step()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "f.pt")
        trainer.save_checkpoint(path)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        trainer.load_checkpoint(path)
        for k, v in model.state_dict().items():
            assert torch.equal(v, before[k])


def test_checkpoint_rebuilds_factored_head_from_recorded_config():
    from icecream_rl.experiments.store import load_agent_checkpoint

    cfg = {"name": "flat_mlp", "hidden_dim": 32, "policy_head": "factored", "pair_rank": 2}
    model = build_model(cfg)
    trainer = PPOTrainer(model=model, model_cfg=cfg, num_envs=2, rollout_steps=8, epochs=1)
    trainer.train_step()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "f.pt")
        trainer.save_checkpoint(path)
        agent = load_agent_checkpoint(path)
    assert isinstance(agent.model.policy_head, FactoredFlatHead)
    assert agent.model.policy_head.pair_rank == 2
