"""League matchmaking with prioritized opponent sampling."""

from __future__ import annotations

import numpy as np
from icecream_rl.agents.base import Agent
from icecream_rl.league.pool import LeaguePool


class LeagueMatchmaker:
    """Selects opponents from league pool with mixture weighting."""

    def __init__(
        self,
        pool: LeaguePool,
        self_play_ratio: float = 0.5,
        historical_ratio: float = 0.3,
        anchor_ratio: float = 0.2,
        seed: int = 42,
        empty_history: str = "anchor",
    ) -> None:
        """``empty_history`` decides what a historical draw returns while the
        pool holds no past snapshots yet: ``"anchor"`` (the original behaviour)
        or ``"self"``."""
        self.pool = pool
        self.self_play_ratio = self_play_ratio
        self.historical_ratio = historical_ratio
        self.anchor_ratio = anchor_ratio
        self.empty_history = empty_history
        self.rng = np.random.default_rng(seed)

    def sample_opponent(self, main_agent: Agent) -> Agent:
        roll = self.rng.random()
        if roll < self.self_play_ratio:
            return main_agent
        elif roll < self.self_play_ratio + self.historical_ratio:
            candidates = [
                e.agent for k, e in self.pool.entries.items() if k not in ("random", "heuristic")
            ]
            if candidates:
                return candidates[int(self.rng.integers(0, len(candidates)))]
            if self.empty_history == "self":
                return main_agent
        # Fall back to anchor
        anchors = [self.pool.get_agent("heuristic"), self.pool.get_agent("random")]
        return self.rng.choice(anchors)
