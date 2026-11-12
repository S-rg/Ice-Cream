"""Regressions for training-pipeline bugs found in the second audit."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from icecream import Game, RuleConfig
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.algos.escher import ESCHERTrainer
from icecream_rl.arena.arena import Arena
from icecream_rl.agents.registry import build_agent
from icecream_rl.league.population import Learner, _CopyPolicy
from icecream_rl.models.registry import build_model
from icecream_rl.models.zoo.composed import ComposedPolicyNet
from icecream_rl.obs.privileged import PRIV_DIM, encode_privileged_state
from icecream_rl.obs.registry import get_obs_view
from icecream_rl.obs.tokens import view_tokens


def test_composed_default_slot_transformer_runs():
    model = ComposedPolicyNet()
    g = Game(RuleConfig())
    g.reset(0)
    mask = torch.from_numpy(g.legal_mask()).unsqueeze(0)
    out = model(view_tokens(g.infoset()), None, mask)
    assert out.logits.shape == mask.shape
    assert torch.isfinite(out.logits[mask]).all()


def test_copy_policy_keeps_one_memory_per_game():
    rules = RuleConfig(num_players=2)
    torch.manual_seed(0)
    model = build_model({"name": "gru_flat"})
    trainer = SimpleNamespace(snapshot_agents=lambda: [NeuralAgent(model)])
    pol = _CopyPolicy(Learner(id="x", index=0, trainer=trainer, algo="escher"), rules)

    games = []
    for seed in (1, 2):
        g = Game(rules)
        g.reset(seed)
        games.append(g)
    infos = [g.infoset() for g in games]
    masks = np.stack([g.legal_mask() for g in games])

    # Env 0 alone, twice.
    pol(0, [0], None, masks[:1], infos[:1])
    pol(0, [0], None, masks[:1], infos[:1])
    alone = pol._h[(0, 0)].clone()

    # Env 0 interleaved with env 3: env 3 must not leak into env 0's memory.
    pol._h.clear()
    pol(0, [0, 3], None, np.stack([masks[0], masks[1]]), [infos[0], infos[1]])
    pol(0, [0], None, masks[:1], infos[:1])
    assert torch.allclose(pol._h[(0, 0)], alone)

    pol.forget(0)
    assert (0, 0) not in pol._h and (3, 0) in pol._h


def test_escher_history_is_ego_centric():
    g = Game(RuleConfig(num_players=2))
    g.reset(5)
    t = ESCHERTrainer.__new__(ESCHERTrainer)
    t.flat = get_obs_view("flat")
    h = t._history(g, 1)
    assert np.array_equal(h[:PRIV_DIM], encode_privileged_state(g, seat=1))


def test_arena_duplicate_deal_counts_add_up():
    rules = RuleConfig(num_players=2)
    res = Arena(rules=rules, n_games=4, duplicate_deals=True, seed=1).play(
        build_agent("heuristic"), build_agent("random")
    )
    assert res.n_deals == 4 and res.n_games == 8
    assert res.a_wins + res.b_wins + res.draws == res.n_deals
