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
trainer (Double DQN, from RLCard), so the shared collector, opponents, league,
checkpoints and per-seat learners all apply.

Reference: the paper OpenSpiel's implementation cites,
https://arxiv.org/abs/2102.01585.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tabletop_rl.agents.base import Agent, AgentCaps
from tabletop_rl.algos.base import neural_policy, register_policy_kind
from tabletop_rl.algos.dqn import DQNTrainer
from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.seat_base import q_values
from tabletop_rl.core.spaces import collate
from tabletop_rl.nn.base import ModelSpec
from tabletop_rl.nn.registry import build_model

ILLEGAL_ACTION_LOGITS_PENALTY = torch.finfo(torch.float).min


def boltzmann_probs(q: torch.Tensor, q_prev: torch.Tensor, legal: torch.Tensor, eta: float) -> torch.Tensor:
    """Boltzmann DQN's policy for a batch: ``q``/``q_prev`` are ``[B, A]`` Q-values."""
    illegal = ~legal
    prev = F.softmax((q_prev / eta).masked_fill(illegal, ILLEGAL_ACTION_LOGITS_PENALTY), dim=-1)
    logits = (prev * (q / eta)).masked_fill(illegal, ILLEGAL_ACTION_LOGITS_PENALTY)
    return F.softmax(logits, dim=-1)


class BoltzmannQAgent(Agent):
    """Plays Boltzmann DQN's evaluation policy from a Q-network and its previous copy."""

    caps = AgentCaps(stochastic=True)

    def __init__(self, q_net: Any, prev_q_net: Any, eta: float = 1.0, device: str = "cpu", name: str = "boltzmann") -> None:
        self.device = torch.device(device)
        self.q = q_net.to(self.device).eval()
        self.prev = prev_q_net.to(self.device).eval()
        self.eta = eta
        self.name = name

    def action_probs(self, obs, mask, ctx):
        o = collate(self.q.spec.obs_space, [obs], self.device)
        allm = torch.ones((1, len(mask)), dtype=torch.bool, device=self.device)
        legal = torch.as_tensor(mask, dtype=torch.bool, device=self.device)[None]
        with torch.no_grad():
            p = boltzmann_probs(q_values(self.q, o, allm, False), q_values(self.prev, o, allm, False), legal, self.eta)
        p = p[0].cpu().numpy().astype(np.float64)
        p[~np.asarray(mask, dtype=bool)] = 0.0
        return p / p.sum()

    def act(self, obs, mask, ctx):
        p = self.action_probs(obs, mask, ctx)
        return int(self.rng.choice(len(p), p=p))


@register_policy_kind("boltzmann")
def _load_boltzmann(entry, temperature, device):
    nets = []
    for sd in (entry["state_dict"], entry["prev_state_dict"]):
        m = build_model(dict(entry["model_cfg"]), ModelSpec.from_dict(entry["model_spec"]))
        m.load_state_dict(sd)
        nets.append(m)
    return BoltzmannQAgent(nets[0], nets[1], entry["eta"], device, entry["name"])


@register_trainer("boltzmann_dqn")
class BoltzmannDQNTrainer(DQNTrainer):
    """DQN training; Boltzmann evaluation policy (see module docstring)."""

    algo_name = "boltzmann_dqn"
    eval_temperature = 1.0

    def __init__(self, make_game, eta: float = 1.0, prev_q_update_every: int = 1000, **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.eta = float(eta)
        self.prev_q_update_every = max(1, int(prev_q_update_every))
        self.prev_models = [copy.deepcopy(m).eval() for m in self.models]
        self._prev_marks = [0] * len(self.models)

    def emit(self, t) -> None:
        super().emit(t)
        k = self.learner_of(t.seat)
        mark = self.learners[k].train_t // self.prev_q_update_every
        if mark > self._prev_marks[k]:
            self.prev_models[k].load_state_dict(self.models[k].state_dict())
            self._prev_marks[k] = mark

    def policies(self):
        out = []
        for name, m, p in zip(self.policy_names_for(), self.models, self.prev_models):
            e = neural_policy(name, m, 1.0)
            e.update(kind="boltzmann", eta=self.eta,
                     prev_state_dict={k: v.detach().cpu() for k, v in p.state_dict().items()})
            out.append(e)
        return out

    def trainer_state(self):
        return {**super().trainer_state(), "prev_marks": list(self._prev_marks)}

    def load_trainer_state(self, state, policies):
        super().load_trainer_state(state, policies)
        for p, e in zip(self.prev_models, policies):
            p.load_state_dict(e["prev_state_dict"])
        self._prev_marks = list(state.get("prev_marks", self._prev_marks))

    def hparams(self):
        return {**super().hparams(), "eta": self.eta, "prev_q_update_every": self.prev_q_update_every}
