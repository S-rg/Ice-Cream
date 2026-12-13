"""Boltzmann DQN: DQN whose playable policy is a softmax over Q-values.

Adapted from OpenSpiel's ``open_spiel/python/pytorch/boltzmann_dqn.py``
(https://github.com/google-deepmind/open_spiel), distributed under the Apache
License, Version 2.0 (see ``licenses/Apache-2.0.txt``):

    Copyright 2019 DeepMind Technologies Limited

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

         http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

Kept from OpenSpiel: training is plain DQN (epsilon-greedy exploration, replay,
target network); the evaluation policy is a softmax over ``Q / eta`` whose
terms are weighted by the softmax policy of a *previous* copy of the Q-network,
``pi(a) ~ exp(pi_prev(a) * Q(a) / eta)`` with ``pi_prev = softmax(Q_prev / eta)``;
illegal actions are excluded after the weighting (a zero weight must not give
an illegal action probability).

Changed: OpenSpiel leaves refreshing the previous network to the caller
(``update_prev_q_network``); here it is copied from the live network every
``prev_q_update_every`` gradient steps. Training runs on this library's DQN
trainer (Double DQN, from RLCard), so the shared collector, league, checkpoints
and per-seat learners all apply.

Reference: the paper OpenSpiel's implementation cites,
https://arxiv.org/abs/2102.01585.
"""

from __future__ import annotations

import copy
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from icecream_rl.agents.base import Agent, AgentCaps, DecisionContext
from icecream_rl.algos.dqn import DQNTrainer, SeatTransition
from icecream_rl.algos.registry import register_trainer

ILLEGAL_ACTION_LOGITS_PENALTY = torch.finfo(torch.float).min


def boltzmann_probs(q: torch.Tensor, q_prev: torch.Tensor, legal: torch.Tensor, eta: float) -> torch.Tensor:
    """Boltzmann DQN's policy for a batch: ``q``/``q_prev`` are ``[B, A]`` Q-values."""
    illegal = ~legal
    prev = F.softmax((q_prev / eta).masked_fill(illegal, ILLEGAL_ACTION_LOGITS_PENALTY), dim=-1)
    logits = (prev * (q / eta)).masked_fill(illegal, ILLEGAL_ACTION_LOGITS_PENALTY)
    return F.softmax(logits, dim=-1)


class BoltzmannQAgent(Agent):
    """Plays Boltzmann DQN's evaluation policy from a Q-network and its previous copy."""

    caps = AgentCaps(obs_view="flat", stateful=False, stochastic=True)

    def __init__(self, q_net: Any, prev_q_net: Any, eta: float = 1.0, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.q = q_net.to(self.device).eval()
        self.prev = prev_q_net.to(self.device).eval()
        self.eta = eta
        self.rng = np.random.default_rng()

    def _q(self, net: Any, obs: np.ndarray, mask: np.ndarray) -> torch.Tensor:
        out = net(
            torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device).reshape(1, -1),
            state=None,
            mask=torch.ones((1, len(mask)), dtype=torch.bool, device=self.device),
            privileged=None,
        )
        return out.logits

    def act(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> int:
        legal = torch.as_tensor(mask, dtype=torch.bool, device=self.device).reshape(1, -1)
        with torch.no_grad():
            probs = boltzmann_probs(self._q(self.q, obs, mask), self._q(self.prev, obs, mask), legal, self.eta)
        p = probs[0].cpu().numpy().astype(np.float64)
        p[~np.asarray(mask, dtype=bool)] = 0.0
        p /= p.sum()
        return int(self.rng.choice(len(p), p=p))


@register_trainer("boltzmann_dqn")
class BoltzmannDQNTrainer(DQNTrainer):
    """DQN training; Boltzmann evaluation policy (see module docstring)."""

    algo_name = "boltzmann_dqn"

    def __init__(self, *args: Any, eta: float = 1.0, prev_q_update_every: int = 1000, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.eta = float(eta)
        self.prev_q_update_every = max(1, int(prev_q_update_every))
        self.hparams.update(eta=self.eta, prev_q_update_every=self.prev_q_update_every)
        self.prev_models = [copy.deepcopy(m).eval() for m in self.models]
        self._prev_marks = [0] * len(self.models)

    def emit(self, t: SeatTransition) -> None:
        super().emit(t)
        k = self.learner_of(t.seat)
        mark = self.learners[k].train_t // self.prev_q_update_every
        if mark > self._prev_marks[k]:
            self.prev_models[k].load_state_dict(self.models[k].state_dict())
            self._prev_marks[k] = mark

    def _agents(self, frozen: bool) -> list[Agent]:
        out = []
        for m, p in zip(self.models, self.prev_models):
            q, prev = (copy.deepcopy(m), copy.deepcopy(p)) if frozen else (m, p)
            out.append(BoltzmannQAgent(q, prev, self.eta, device=str(self.device)))
        return out

    def eval_agents(self) -> tuple[list[Agent], list[str]]:
        agents = self._agents(frozen=False)
        names = [f"seat{p}" for p in range(len(agents))] if len(agents) > 1 else ["policy"]
        return agents, names

    def snapshot_agents(self) -> list[Agent]:
        return self._agents(frozen=True)

    def save_checkpoint(self, path: str):
        manifest = super().save_checkpoint(path)
        data = torch.load(path, map_location="cpu")
        data["prev_models_state_dict"] = [p.state_dict() for p in self.prev_models]
        data["prev_marks"] = list(self._prev_marks)
        torch.save(data, path)
        return manifest

    def load_checkpoint(self, path: str) -> None:
        super().load_checkpoint(path)
        ckpt = torch.load(path, map_location=self.device)
        for p, sd in zip(self.prev_models, ckpt.get("prev_models_state_dict", [])):
            p.load_state_dict(sd)
        self._prev_marks = list(ckpt.get("prev_marks", self._prev_marks))
