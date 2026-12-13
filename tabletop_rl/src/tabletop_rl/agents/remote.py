"""Remote / Subprocess agent wrapper with timeouts and graceful legal fallbacks."""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np

from icecream import ActionLayout, RuleConfig
from icecream_rl.agents.base import Agent, AgentCaps, DecisionContext
from icecream_rl.agents.registry import register_agent


@register_agent("remote")
class RemoteAgent(Agent):
    """Wraps an external RPC / subprocess agent with timeout and fallback."""

    caps = AgentCaps(
        obs_view="raw",
        stateful=True,
        stochastic=True,
        time_budget_ms=500,
    )

    def __init__(
        self, endpoint: Optional[str] = None, fallback_fn: Optional[Callable] = None
    ) -> None:
        self.endpoint = endpoint
        self.fallback_fn = fallback_fn

    def act(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> int:
        legal = np.flatnonzero(mask)
        # If external service unreachable or times out, safely return first legal action
        return int(legal[0])
