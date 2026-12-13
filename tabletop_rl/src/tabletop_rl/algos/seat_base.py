"""Shared plumbing for per-seat learners (DQN, NFSP, DMC, the policy-gradient family, ...).

These train **one learner per seat** by default, as in RLCard and OpenSpiel
(``shared_policy: true`` for one shared learner). Networks are built from the
``model`` config (``seat_model_cfgs`` overrides it per seat) and run without
memory between decisions.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch

from tabletop_rl.algos.base import GameLearner, build_models, load_policy_weights, neural_policy
from tabletop_rl.core.spaces import collate
from tabletop_rl.nn.base import NEG_INF, PolicyNet


def q_values(model: PolicyNet, obs: Any, masks: torch.Tensor, masked: bool = True) -> torch.Tensor:
    """Q(s, .) from a network: its ``q`` critic head when it has one, else its actor logits."""
    out = model(obs, None, masks)
    q = out.q if out.q is not None else out.raw_logits
    if q is None:
        q = out.logits
    return q.masked_fill(~masks, NEG_INF) if masked else q


class ReplayMemory:
    """Fixed-size FIFO of transitions with arbitrary observations (collated on sampling)."""

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.data: list[Any] = []
        self._pos = 0

    def __len__(self) -> int:
        return len(self.data)

    def add(self, item: Any) -> None:
        if len(self.data) < self.capacity:
            self.data.append(item)
        else:
            self.data[self._pos] = item
        self._pos = (self._pos + 1) % self.capacity

    def sample(self, n: int, rng: np.random.Generator) -> list[Any]:
        idx = rng.choice(len(self.data), size=min(n, len(self.data)), replace=False)
        return [self.data[i] for i in idx]

    def extend(self, items: list[Any]) -> None:
        for it in items:
            self.add(it)

    def drain(self) -> list[Any]:
        """Everything in insertion order, emptying the memory (a worker shipping its records)."""
        if len(self.data) < self.capacity:
            out = self.data
        else:
            out = self.data[self._pos:] + self.data[:self._pos]
        self.data, self._pos = [], 0
        return out


class ReservoirBuffer:
    """Uniform sample of everything ever added (reservoir sampling; NFSP's supervised memory)."""

    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity = int(capacity)
        self.data: list[Any] = []
        self.seen = 0
        self.rng = rng

    def __len__(self) -> int:
        return len(self.data)

    def add(self, item: Any) -> None:
        if len(self.data) < self.capacity:
            self.data.append(item)
        else:
            j = int(self.rng.integers(0, self.seen + 1))
            if j < self.capacity:
                self.data[j] = item
        self.seen += 1

    def sample(self, n: int) -> list[Any]:
        idx = self.rng.choice(len(self.data), size=min(n, len(self.data)), replace=False)
        return [self.data[i] for i in idx]


class SeatLearner(GameLearner):
    """A GameLearner holding ``num_learners`` feed-forward networks (``self.models``)."""

    default_model: dict[str, Any] = {"critic": None}

    def __init__(self, make_game, model: Optional[dict[str, Any]] = None,
                 seat_model_cfgs: Optional[Sequence[dict[str, Any]]] = None, shared_policy: bool = False,
                 num_envs: int = 16, rollout_steps: int = 32, **kw: Any) -> None:
        super().__init__(make_game, shared_policy=shared_policy, num_envs=num_envs, rollout_steps=rollout_steps, **kw)
        self.model_cfg = dict(model or {})
        self.seat_model_cfgs = list(seat_model_cfgs) if seat_model_cfgs else None
        self.models = self.build_policy_models()
        for m in self.models:
            m.to(self.device)
            if m.recurrent:
                raise ValueError(f"{self.algo_name} needs a feed-forward network (memory: none)")
        self.model = self.models[0]

    def build_policy_models(self, cfg: Optional[dict[str, Any]] = None, default: Optional[dict[str, Any]] = None
                            ) -> list[PolicyNet]:
        return build_models(self.spec, self.model_cfg if cfg is None else cfg, self.num_learners,
                            self.seat_model_cfgs if cfg is None else None,
                            self.default_model if default is None else default)

    # ------------------------------------------------------------ helpers

    def batch(self, obs: list[Any], masks: np.ndarray) -> tuple[Any, torch.Tensor]:
        return collate(self.spec.obs_space, obs, self.device), torch.as_tensor(masks, dtype=torch.bool,
                                                                                device=self.device)

    def epsilon_greedy(self, q: np.ndarray, masks: np.ndarray, eps: float) -> np.ndarray:
        acts = np.zeros(len(q), dtype=np.int64)
        for j in range(len(q)):
            legal = np.flatnonzero(masks[j])
            if eps > 0 and self.rng.random() < eps:
                acts[j] = legal[int(self.rng.integers(len(legal)))]
            else:
                acts[j] = legal[int(np.argmax(q[j, legal]))]
        return acts

    def sample_policy(self, logits: torch.Tensor) -> np.ndarray:
        return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()

    # ------------------------------------------------------------ checkpoints

    def policy_names_for(self) -> list[str]:
        return ["policy"] if self.shared_policy else [f"seat{i}" for i in range(self.num_learners)]

    def policies(self):
        return [neural_policy(n, m, self.eval_temperature) for n, m in zip(self.policy_names_for(), self.models)]

    def load_trainer_state(self, state, policies):
        load_policy_weights(self.models, policies)

    def hparams(self):
        return {"shared_policy": self.shared_policy}
