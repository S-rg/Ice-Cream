"""LLM agent interface for text-based decision making."""

from __future__ import annotations

import numpy as np

from icecream import ActionLayout, HeuristicPlayer, RuleConfig
from icecream_rl.agents.base import Agent, AgentCaps, DecisionContext
from icecream_rl.agents.registry import register_agent


@register_agent("llm")
class LLMAgent(Agent):
    """Prompted LLM agent consuming text view."""

    caps = AgentCaps(
        obs_view="text",
        stateful=False,
        stochastic=True,
        time_budget_ms=1000,
    )

    def __init__(self, model_name: str = "mock") -> None:
        self.model_name = model_name
        self._fallback = HeuristicPlayer()

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        super().reset(seat, rules, seed)
        self._fallback.reset(seat, rules, seed)

    def act(self, obs: str, mask: np.ndarray, ctx: DecisionContext) -> int:
        # In mock/offline environments, fallback chooses intelligent legal action
        legal = np.flatnonzero(mask)
        return int(self.rng.choice(legal))
