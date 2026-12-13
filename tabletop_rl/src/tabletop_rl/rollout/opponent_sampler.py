"""Opponent sampler routing seats to learner or league opponents."""

from __future__ import annotations

from typing import Sequence
import numpy as np
from icecream_rl.agents.base import Agent
from icecream_rl.agents.rule_based import HeuristicRLAgent, RandomRLAgent


class OpponentSampler:
    """Samples opponent agents for seats not controlled by the primary learner."""

    def __init__(
        self,
        pool: Sequence[Agent] | None = None,
        anchor_ratio: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.pool = list(pool) if pool is not None else []
        self.anchor_ratio = anchor_ratio
        self.rng = np.random.default_rng(seed)
        self.anchors: list[Agent] = [HeuristicRLAgent(), RandomRLAgent()]

    def sample_opponent(self) -> Agent:
        """Sample an opponent: anchor or past checkpoint."""
        if not self.pool or self.rng.random() < self.anchor_ratio:
            return self.rng.choice(self.anchors)
        return self.rng.choice(self.pool)

    def add_to_pool(self, agent: Agent) -> None:
        self.pool.append(agent)
