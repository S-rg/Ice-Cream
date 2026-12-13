# Copyright 2021 RLCard Team of Texas A&M University
# Copyright 2021 DouZero Team of Kwai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED from RLCard's rlcard/agents/dmc_agent/{trainer.py,utils.py,model.py}
# (https://github.com/datamllab/rlcard) for this library.
# Changes: the multi-process actors, shared-memory buffers and learner threads
# are replaced by in-process collection over a batch of games
# (MultiSeatCollector) feeding per-seat FIFO buffers; a learning step runs
# whenever a seat has unroll_length * batch_size samples, matching RLCard's
# T x B batches; the network is any network from the model config (default
# dmc_mlp, RLCard's DMCNet); opponents come from any opponent provider;
# checkpoints use this library's format.
"""Deep Monte-Carlo (DMC) trainer, the algorithm behind DouZero.

Each seat has its own Q-network. Actions are chosen epsilon-greedily on
Q(s, a) (``exp_epsilon``, default 0.01). When a game ends, every decision that
seat made in it is labelled with the seat's final reward of that game — a
Monte-Carlo target with no bootstrapping — and the network is regressed onto
those targets with MSE, RMSprop and gradient clipping, using RLCard's defaults.

Reference: Zha et al., "DouZero: Mastering DouDizhu with Self-Play Deep
Reinforcement Learning", ICML 2021.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.seat_base import SeatLearner, q_values
from tabletop_rl.core.spaces import collate


@register_trainer("dmc")
class DMCTrainer(SeatLearner):
    """Deep Monte-Carlo with one Q-network per seat (RLCard default)."""

    uses_live_games = False

    algo_name = "dmc"
    eval_temperature = 0.0
    default_model = {"name": "dmc_mlp"}

    def __init__(self, make_game, exp_epsilon: float = 0.01, unroll_length: int = 100, batch_size: int = 32,
                 learning_rate: float = 0.0001, alpha: float = 0.99, momentum: float = 0.0, epsilon: float = 0.00001,
                 max_grad_norm: float = 40.0, **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.exp_epsilon = float(exp_epsilon)
        self.samples_per_update = int(unroll_length) * int(batch_size)
        self.max_grad_norm = float(max_grad_norm)
        self._hp = dict(exp_epsilon=exp_epsilon, unroll_length=unroll_length, batch_size=batch_size,
                        learning_rate=learning_rate, alpha=alpha, momentum=momentum, epsilon=epsilon,
                        max_grad_norm=max_grad_norm)
        self.optimizers = [torch.optim.RMSprop(m.parameters(), lr=learning_rate, momentum=momentum, eps=epsilon,
                                               alpha=alpha) for m in self.models]
        self._episode: dict[tuple[int, int], list[tuple[Any, int]]] = {}
        self._fifo: list[list[tuple[Any, int, float]]] = [[] for _ in self.models]
        self.finish_init()

    def bind_envs(self, num_envs: int) -> None:
        self._episode = {}

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        m = self.models[self.learner_of(seat)]
        m.eval()
        o, mk = self.batch(obs, masks)
        with torch.no_grad():
            q = q_values(m, o, mk).cpu().numpy()
        return self.epsilon_greedy(q, masks, self.exp_epsilon), None

    def emit(self, t) -> None:
        key = (t.env, t.seat)
        self._episode.setdefault(key, []).append((t.obs, t.action))
        if t.done:
            fifo = self._fifo[self.learner_of(t.seat)]
            for o, a in self._episode.pop(key):
                fifo.append((o, a, float(t.reward) * self.reward_scale))

    def _q_sa(self, m, obs, act) -> torch.Tensor:
        if hasattr(m, "q_values"):
            return m.q_values(obs, act)
        allm = torch.ones((act.shape[0], self.num_actions), dtype=torch.bool, device=self.device)
        return q_values(m, obs, allm, masked=False).gather(1, act[:, None]).squeeze(1)

    def _learn(self, k: int) -> float:
        batch, self._fifo[k] = self._fifo[k][: self.samples_per_update], self._fifo[k][self.samples_per_update:]
        obs = collate(self.spec.obs_space, [b[0] for b in batch], self.device)
        act = torch.as_tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        target = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        m = self.models[k]
        m.train()
        loss = ((self._q_sa(m, obs, act) - target) ** 2).mean()
        self.optimizers[k].zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), self.max_grad_norm)
        self.optimizers[k].step()
        m.eval()
        return float(loss.item())

    def end_collect(self) -> dict[str, float]:
        losses = []
        for k in range(len(self.models)):
            while len(self._fifo[k]) >= self.samples_per_update:
                losses.append(self._learn(k))
        return {"loss": float(np.mean(losses)) if losses else 0.0, "steps": float(self.total_steps),
                "samples_waiting": float(sum(len(f) for f in self._fifo))}

    def trainer_state(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_trainer_state(self, state, policies):
        super().load_trainer_state(state, policies)
        for o, s in zip(self.optimizers, state.get("optimizers", [])):
            o.load_state_dict(s)

    def hparams(self):
        return {**super().hparams(), **self._hp}
