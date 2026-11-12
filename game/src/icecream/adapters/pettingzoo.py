"""PettingZoo AEC (Agent-Environment-Cycle) wrapper for Ice Cream."""

from __future__ import annotations

from typing import Any, Optional
import numpy as np

from icecream._core.actions import ActionLayout
from icecream._core.config import RuleConfig
from icecream._core.engine import Game


class IceCreamPettingZooEnv:
    """PettingZoo-compatible AEC environment interface."""

    metadata = {"render_modes": ["human"], "name": "icecream_v0"}

    def __init__(self, rules: RuleConfig | None = None) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.game = Game(self.rules)
        self.layout = ActionLayout(self.rules.num_players, self.rules.max_slots)
        self.agents = [f"player_{i}" for i in range(self.rules.num_players)]
        self.possible_agents = list(self.agents)
        self.agent_selection: str = self.agents[0]
        self.rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos: dict[str, dict[str, Any]] = {a: {} for a in self.agents}

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        self.game.reset(seed)
        self.agents = list(self.possible_agents)
        self.agent_selection = self.agents[self.game.current_player]
        self.rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

    def observe(self, agent: str) -> dict[str, Any]:
        seat = self.agents.index(agent)
        info = self.game.infoset(seat)
        mask = self.game.legal_mask() if seat == self.game.current_player else np.zeros(self.layout.total_actions, dtype=bool)
        return {
            "observation": info,
            "action_mask": mask,
        }

    def step(self, action: int) -> None:
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            return

        res = self.game.step(action)
        if res.done:
            scores = res.returns
            # Lower score is better; reward is negative score difference
            mean_score = np.mean(scores)
            for idx, a in enumerate(self.agents):
                self.rewards[a] = float(mean_score - scores[idx])
                self.terminations[a] = True
        else:
            for a in self.agents:
                self.rewards[a] = 0.0

        if not self.game.is_terminal:
            self.agent_selection = self.agents[self.game.current_player]
