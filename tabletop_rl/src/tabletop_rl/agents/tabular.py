"""Tabular Q-learning agent with discretized state abstraction."""

from __future__ import annotations

from typing import Any
import numpy as np

from icecream import ActionLayout, InfoSet, NONE_CARD, RuleConfig
from icecream_rl.agents.base import Agent, AgentCaps, DecisionContext
from icecream_rl.agents.registry import register_agent


@register_agent("tabular_q")
class TabularQAgent(Agent):
    """Tabular agent using abstracted state representation."""

    caps = AgentCaps(obs_view="raw", stateful=False, stochastic=True)

    def __init__(self, epsilon: float = 0.05) -> None:
        self.epsilon = epsilon
        self.q_table: dict[tuple, np.ndarray] = {}

    def state_key(self, info: InfoSet) -> tuple:
        return self._state_key(info)

    def _state_key(self, info: InfoSet) -> tuple:
        # Abstracted state: (phase, discretized own score, discretized opp score, drawn card)
        my_s = int(min(20, max(0, round(info.expected_score(0)))))
        opp_s = int(
            min(
                20,
                max(
                    0,
                    round(
                        min(
                            info.expected_score(o)
                            for o in range(1, info.num_players)
                        )
                    ),
                ),
            )
        )
        return (info.phase, my_s, opp_s, info.drawn)

    def act(self, obs: InfoSet, mask: np.ndarray, ctx: DecisionContext) -> int:
        legal_actions = np.flatnonzero(mask)
        if len(legal_actions) == 0:
            raise RuntimeError("No legal actions")

        key = self._state_key(obs)
        if key not in self.q_table:
            # Unseen state: play from zeros without growing the table.
            q_vals = np.zeros(ctx.layout.total_actions, dtype=np.float32)
            if self.rng.random() < self.epsilon:
                return int(self.rng.choice(legal_actions))
            return int(legal_actions[np.argmax(q_vals[legal_actions])])

        # Epsilon-greedy
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal_actions))

        q_vals = self.q_table[key]
        masked_q = np.full_like(q_vals, -1e9)
        masked_q[legal_actions] = q_vals[legal_actions]
        return int(np.argmax(masked_q))


def infoset_key(info: InfoSet) -> str:
    """Stable key for an information set: a hash of the player's flat observation.

    RLCard keys CFR tables by ``obs.tostring()``; hashing keeps keys short when
    the observation is FLAT_OBS_DIM floats.
    """
    import hashlib

    from icecream_rl.obs.registry import get_obs_view

    obs = np.ascontiguousarray(get_obs_view("flat")(info), dtype=np.float32)
    return hashlib.sha1(obs.tobytes()).hexdigest()


class CFRPolicyAgent(Agent):
    """Plays a CFR average policy table; uniform over legal actions in unseen states.

    ``temperature`` 0 plays the most likely action; any positive value samples
    from the average policy, which is the strategy CFR's guarantees apply to.
    """

    caps = AgentCaps(obs_view="raw", stateful=False, stochastic=True)

    def __init__(
        self,
        average_policy: dict[str, np.ndarray],
        num_actions: int,
        temperature: float = 1.0,
    ) -> None:
        self.average_policy = average_policy
        self.num_actions = num_actions
        self.temperature = temperature
        self.rng = np.random.default_rng()

    def action_probs(self, info: InfoSet, mask: np.ndarray) -> np.ndarray:
        legal = np.flatnonzero(mask)
        table = self.average_policy.get(infoset_key(info))
        probs = np.zeros(len(mask))
        if table is not None and table[legal].sum() > 0:
            probs[legal] = table[legal] / table[legal].sum()
        else:
            probs[legal] = 1.0 / len(legal)
        return probs

    def act(self, obs: InfoSet, mask: np.ndarray, ctx: DecisionContext) -> int:
        probs = self.action_probs(obs, mask)
        if self.temperature <= 0:
            return int(np.argmax(probs))
        return int(self.rng.choice(len(probs), p=probs))
