"""Vectorized environment wrapping BatchGame for parallel rollouts."""

from __future__ import annotations

from typing import Any
import numpy as np

from icecream import BatchGame, BatchStep, InfoSet, RuleConfig


class VecEnv:
    """Vectorized environment manager wrapping BatchGame."""

    def __init__(
        self,
        num_envs: int = 16,
        rules: RuleConfig | None = None,
        auto_reset: bool = True,
        seed: int | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.rules = rules if rules is not None else RuleConfig()
        self.batch_game = BatchGame(
            num_envs, rules=self.rules, auto_reset=auto_reset, seed=seed
        )

    def reset(self, seeds: np.ndarray | None = None) -> None:
        self.batch_game.reset(seeds)

    def current_players(self) -> np.ndarray:
        return self.batch_game.current_players()

    def legal_masks(self) -> np.ndarray:
        return self.batch_game.legal_masks()

    def infosets(self) -> list[InfoSet]:
        return self.batch_game.infosets()

    def step(self, actions: np.ndarray) -> BatchStep:
        return self.batch_game.step(actions)
