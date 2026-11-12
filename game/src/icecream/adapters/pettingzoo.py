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
        self._cumulative_rewards = {a: 0.0 for a in self.agents}

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        self.game.reset(seed)
        self.agents = list(self.possible_agents)
        self.agent_selection = self.agents[self.game.current_player]
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

    def observe(self, agent: str) -> dict[str, Any]:
        seat = self.possible_agents.index(agent)
        info = self.game.infoset(seat)
        live = not self.game.is_terminal and seat == self.game.current_player
        mask = self.game.legal_mask() if live else np.zeros(self.layout.total_actions, dtype=bool)
        return {
            "observation": info,
            "action_mask": mask,
        }

    def last(self, observe: bool = True) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        a = self.agent_selection
        obs = self.observe(a) if observe else None
        return (
            obs,
            self._cumulative_rewards[a],
            self.terminations[a],
            self.truncations[a],
            self.infos[a],
        )

    def step(self, action: Optional[int]) -> None:
        a = self.agent_selection
        if self.terminations[a] or self.truncations[a]:
            # AEC "dead step": the agent saw its final reward; it leaves, and
            # the next finished agent is selected until none are left.
            if action is not None:
                raise ValueError("step() of a terminated agent takes action=None")
            self._cumulative_rewards.pop(a, None)
            self.agents.remove(a)
            if self.agents:
                self.agent_selection = self.agents[0]
            return

        for x in self.agents:
            self.rewards[x] = 0.0
        self._cumulative_rewards[a] = 0.0

        res = self.game.step(action)
        if res.done:
            scores = res.returns
            # Lower score is better; reward is negative score difference
            mean_score = np.mean(scores)
            for idx, x in enumerate(self.possible_agents):
                self.rewards[x] = float(mean_score - scores[idx])
                self._cumulative_rewards[x] = self._cumulative_rewards.get(x, 0.0) + self.rewards[x]
                self.terminations[x] = True
            # Every agent is now dead; step(None) walks through them.
            self.agent_selection = self.agents[0]
        else:
            self.agent_selection = self.possible_agents[self.game.current_player]
