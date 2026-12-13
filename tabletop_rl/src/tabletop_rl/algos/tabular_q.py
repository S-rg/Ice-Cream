"""Tabular Q-learning, one table shared by every seat.

States are keyed by the player's observation (``state_key: observation``, the
default, which identifies an information state whenever observations carry the
player's history) or by the game's ``infostate_key`` (``state_key: infostate``).
Updates are one-step Q-learning on each player's own decisions,
``Q(s,a) += lr * (r + gamma * max_a' Q(s',a') - Q(s,a))``, the next state being
the player's next decision. For small games; the table grows with every state seen.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from tabletop_rl.algos.base import GameLearner, table_policy
from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.core.spaces import Space, flatten_one


def obs_key(space: Space, obs: Any) -> str:
    v = np.round(flatten_one(space, obs).astype(np.float64), 6)
    return hashlib.sha1(v.tobytes()).hexdigest()[:16]


@register_trainer("tabular_q")
class TabularQTrainer(GameLearner):
    algo_name = "tabular_q"
    eval_temperature = 0.0

    def __init__(self, make_game, lr: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1,
                 state_key: str = "observation", num_envs: int = 16, rollout_steps: int = 32, **kw: Any) -> None:
        kw.pop("model", None)
        kw.pop("shared_policy", None)
        if state_key == "infostate":
            self.required_capabilities = ("infostate_key",)
        elif state_key != "observation":
            raise ValueError("state_key must be 'observation' or 'infostate'")
        super().__init__(make_game, shared_policy=True, num_envs=num_envs, rollout_steps=rollout_steps, **kw)
        self.lr, self.gamma, self.epsilon = float(lr), float(gamma), float(epsilon)
        self.state_key = state_key
        self.q_table: dict[str, np.ndarray] = {}
        self.finish_init()

    def _key(self, obs: Any, game: Any, seat: int) -> str:
        if self.state_key == "infostate":
            return game.infostate_key(seat)
        return obs_key(self.spec.obs_space, obs)

    def _q(self, key: str) -> np.ndarray:
        q = self.q_table.get(key)
        return q if q is not None else np.zeros(self.num_actions, dtype=np.float32)

    def begin_collect(self) -> None:
        self._errs: list[float] = []

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        self._ctx = ctx  # the collector driving us (ours, or a league's), for next-state keys
        acts = np.zeros(len(idxs), dtype=np.int64)
        metas = []
        for j, i in enumerate(idxs):
            key = self._key(obs[j], ctx.game(i), seat)
            metas.append(key)
            legal = np.flatnonzero(masks[j])
            if self.rng.random() < self.epsilon:
                acts[j] = legal[int(self.rng.integers(len(legal)))]
                continue
            q = self._q(key)[legal]
            best = np.flatnonzero(q == q.max())
            acts[j] = legal[best[int(self.rng.integers(len(best)))]]
        return acts, metas

    def emit(self, t) -> None:
        q = self.q_table.setdefault(t.meta, np.zeros(self.num_actions, dtype=np.float32))
        target = self.reward(t, self.gamma)
        if not t.done:
            nxt = self._key(t.next_obs, self._ctx.game(t.env), t.seat) if self.state_key == "infostate" \
                else obs_key(self.spec.obs_space, t.next_obs)
            target += self.gamma * float(self._q(nxt)[np.flatnonzero(t.next_mask)].max())
        td = target - q[t.action]
        q[t.action] += self.lr * td
        self._errs.append(float(td * td))

    def end_collect(self) -> dict[str, float]:
        return {"td_error": float(np.mean(self._errs)) if self._errs else 0.0, "states": float(len(self.q_table)),
                "steps": float(self.total_steps)}

    def greedy_table(self) -> dict[str, np.ndarray]:
        """The Q-table itself; agents play its argmax over legal actions."""
        return {k: v.copy() for k, v in self.q_table.items()}

    def policies(self):
        p = table_policy("policy", self.greedy_table(), 0.0)
        p["key"] = self.state_key
        p["values_are_q"] = True
        return [p]

    def load_trainer_state(self, state, policies):
        self.q_table = {k: np.asarray(v, dtype=np.float32) for k, v in policies[0]["table"].items()}

    def hparams(self):
        return {"lr": self.lr, "gamma": self.gamma, "epsilon": self.epsilon, "state_key": self.state_key}
