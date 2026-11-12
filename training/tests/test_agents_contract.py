"""Universal agent contract tests: parametrized over the agent registry."""

from __future__ import annotations

import numpy as np
import pytest

from icecream import ActionLayout, Game, RuleConfig
from icecream_rl.agents.base import Agent
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.agents.registry import AGENT_REGISTRY, build_agent
from icecream_rl.models.zoo.flat_models import FlatMLPPolicyNet
from icecream_rl.models.zoo.slot_transformer_gru import SlotTransformerGRU
from icecream_rl.obs.registry import get_obs_view


@pytest.fixture(params=["random", "heuristic", "card_counting", "determinized_mc", "tabular_q"])
def agent_name(request):
    return request.param


def test_agent_always_picks_legal_actions(agent_name):
    """Assert agent returns only actions that are true in the legal mask."""
    agent: Agent = build_agent(agent_name)
    rules = RuleConfig(num_players=2, max_slots=4)
    layout = ActionLayout(2, 4)

    for seed in range(3):
        agent.reset(seat=0, rules=rules, seed=seed)
        game = Game(rules)
        game.reset(seed)

        while not game.is_terminal:
            curr = game.current_player
            mask = game.legal_mask()
            info = game.infoset(curr)

            if curr == 0:
                action = agent.act_player(info, mask)
                assert mask[action], f"Agent {agent_name} picked illegal action {action}"
                game.step(action)
            else:
                legal = np.flatnonzero(mask)
                game.step(int(legal[0]))


def test_agent_reset_clears_memory(agent_name):
    """Verify reset(seed) produces deterministic behavior for deterministic runs."""
    agent: Agent = build_agent(agent_name)
    rules = RuleConfig(num_players=2, max_slots=4)

    game = Game(rules)
    game.reset(100)
    info = game.infoset(0)
    mask = game.legal_mask()

    agent.reset(0, rules, seed=42)
    act1 = agent.act_player(info, mask)

    agent.reset(0, rules, seed=42)
    act2 = agent.act_player(info, mask)

    assert act1 == act2, f"Agent {agent_name} not deterministic after reset"


def test_neural_agent_contract():
    """Verify NeuralAgent wrapping SlotTransformerGRU and FlatMLP satisfies contract."""
    st_model = SlotTransformerGRU(d_model=64, d_rnn=64, max_players=2, max_slots=4)
    mlp_model = FlatMLPPolicyNet(num_players=2, max_slots=4)

    for model in [st_model, mlp_model]:
        agent = NeuralAgent(model=model, temperature=0.0)
        rules = RuleConfig(num_players=2, max_slots=4)
        agent.reset(0, rules, seed=123)

        game = Game(rules)
        game.reset(123)
        info = game.infoset(0)
        mask = game.legal_mask()

        action = agent.act_player(info, mask)
        assert mask[action]
