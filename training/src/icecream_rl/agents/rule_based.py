"""Rule-based agents registered in the RL framework."""

from __future__ import annotations

import numpy as np

from icecream import (
    ActionLayout,
    HeuristicPlayer,
    InfoSet,
    NONE_CARD,
    Phase,
    RandomPlayer,
    RuleConfig,
    card_value,
)
from icecream_rl.agents.base import Agent, AgentCaps, DecisionContext
from icecream_rl.agents.registry import register_agent


@register_agent("random")
class RandomRLAgent(Agent):
    """Uniform random agent."""

    caps = AgentCaps(obs_view="raw", stateful=False, stochastic=True)

    def __init__(self, seed: int | None = None) -> None:
        self.bot = RandomPlayer(seed)

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        super().reset(seat, rules, seed)
        self.bot.reset(seat, rules, seed)

    def act(self, obs: InfoSet, mask: np.ndarray, ctx: DecisionContext) -> int:
        return self.bot.act(obs, mask)


@register_agent("heuristic")
class HeuristicRLAgent(Agent):
    """Standard heuristic bot."""

    caps = AgentCaps(obs_view="raw", stateful=False, stochastic=True)

    def __init__(self, seed: int | None = None) -> None:
        self.bot = HeuristicPlayer(seed)

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        super().reset(seat, rules, seed)
        self.bot.reset(seat, rules, seed)

    def act(self, obs: InfoSet, mask: np.ndarray, ctx: DecisionContext) -> int:
        return self.bot.act(obs, mask)


@register_agent("card_counting")
class CardCountingAgent(Agent):
    """Advanced heuristic bot utilizing exact card counting and probability expectations."""

    caps = AgentCaps(obs_view="raw", stateful=False, stochastic=True)

    def act(self, obs: InfoSet, mask: np.ndarray, ctx: DecisionContext) -> int:
        layout = ctx.layout
        phase = obs.phase

        # 1. Matching gamble: if MATCH is legal and expected value of matching an unknown card is positive
        if phase == Phase.REACT:
            target = obs.discard_top
            if target != NONE_CARD:
                # Check for guaranteed match
                for s in range(self.rules.max_slots):
                    if mask[layout.encode_match(s)] and obs.known[0, s] == target:
                        return layout.encode_match(s)

                # Probabilistic match: check unseen distribution
                dist = obs.unseen_distribution()
                prob = dist[target]
                # If probability of match > 0.40 and penalty is enabled, it may be a good gamble
                if prob > 0.45:
                    for s in range(self.rules.max_slots):
                        if mask[layout.encode_match(s)] and obs.known[0, s] == -1:
                            return layout.encode_match(s)
            return layout.encode_pass()

        # Fall back to standard heuristic for other phases
        h_bot = HeuristicPlayer()
        h_bot.reset(self.seat, self.rules, int(self.rng.integers(0, 2**31 - 1)))
        return h_bot.act(obs, mask)
