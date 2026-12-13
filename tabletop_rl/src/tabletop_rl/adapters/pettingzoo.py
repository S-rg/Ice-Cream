"""A PettingZoo AEC environment as a :class:`~tabletop_rl.core.game.Game`.

Works with turn-based environments whose observations are
``{"observation": array, "action_mask": array}`` (the PettingZoo classic
convention). Rewards are summed per agent over the game and reported as
returns. AEC environments cannot be copied, so search and CFR methods are
not available on them. Image-like observations stored channels-last
(``H x W x C``, as PettingZoo's board games do) are transposed to
channels-first, which the ``cnn`` encoder expects; pass
``channels_first=False`` to keep them as they are.

    from pettingzoo.classic import connect_four_v3
    game = PettingZooGame(lambda: connect_four_v3.env())
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from tabletop_rl.core.game import TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box


class PettingZooGame(Game):
    def __init__(self, make_env: Callable[[], Any], name: Optional[str] = None,
                 channels_first: Optional[bool] = None) -> None:
        self.make_env = make_env
        self.env = make_env()
        self.env.reset()
        self.agents = list(self.env.possible_agents)
        first = self.agents[0]
        act_space = self.env.action_space(first)
        obs_space = self.env.observation_space(first)
        inner = obs_space["observation"] if hasattr(obs_space, "spaces") and "observation" in obs_space.spaces else obs_space
        shape = tuple(inner.shape)
        if channels_first is None:
            channels_first = len(shape) == 3 and shape[2] < min(shape[0], shape[1])
        self._transpose = bool(channels_first) and len(shape) == 3
        if self._transpose:
            shape = (shape[2], shape[0], shape[1])
        self.spec = GameSpec(
            name=name or f"pettingzoo:{getattr(self.env, 'metadata', {}).get('name', 'env')}",
            num_players=len(self.agents),
            num_actions=int(act_space.n),
            obs_space=Box(shape),
            perfect_information=False,
        )
        self._totals = np.zeros(len(self.agents), dtype=np.float32)
        self._done = False

    def reset(self, seed: Optional[int] = None) -> None:
        self.env.reset(seed=seed)
        self._totals[:] = 0
        self._done = False
        self._skip_dead()

    def _skip_dead(self) -> None:
        # In AEC, finished agents must still be stepped with None until removed.
        while self.env.agents:
            a = self.env.agent_selection
            if self.env.terminations.get(a) or self.env.truncations.get(a):
                self.env.step(None)
                self._collect()
                continue
            return
        self._done = True

    def _collect(self) -> None:
        """Add the rewards of the step just taken (AEC clears them every step)."""
        for i, a in enumerate(self.agents):
            self._totals[i] += float(self.env.rewards.get(a, 0.0))

    def current_player(self) -> int:
        if self.is_terminal():
            return TERMINAL
        return self.agents.index(self.env.agent_selection)

    def legal_mask(self) -> np.ndarray:
        if self.is_terminal():
            return np.zeros(self.spec.num_actions, dtype=bool)
        obs = self.env.observe(self.env.agent_selection)
        if isinstance(obs, dict) and "action_mask" in obs:
            return np.asarray(obs["action_mask"], dtype=bool)
        return np.ones(self.spec.num_actions, dtype=bool)

    def step(self, action: int) -> None:
        self.env.step(int(action))
        self._collect()
        self._skip_dead()

    def is_terminal(self) -> bool:
        return self._done or not self.env.agents

    def returns(self) -> np.ndarray:
        return self._totals.copy()

    def observation(self, player: int) -> np.ndarray:
        obs = self.env.observe(self.agents[player])
        if isinstance(obs, dict):
            obs = obs["observation"]
        obs = np.asarray(obs, dtype=np.float32)
        if self._transpose:
            obs = obs.transpose(2, 0, 1)
        return np.ascontiguousarray(obs).reshape(self.spec.obs_space.shape)
