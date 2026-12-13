# Copyright 2019 Matthew Judell. All rights reserved.
# Copyright 2019 DATA Lab at Texas A&M University. All rights reserved.
# Copyright 2019 DeepMind Technologies Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED from RLCard's rlcard/agents/nfsp_agent.py
# (https://github.com/datamllab/rlcard) for this library.
# Changes: the average-policy network and the inner Q-network are any networks
# from the model config instead of fixed MLPs; the average policy's softmax is
# taken over legal actions only; data comes from a batch of games via the
# multi-seat collector with the best-response/average-policy mode sampled per
# seat per game; the reservoir buffer stores the action index (equivalent to
# RLCard's one-hot action probabilities); and
# checkpoints use this library's format without the replay/reservoir buffers
# (both refill before training resumes); and rl_learning_rate defaults to 1e-4
# rather than RLCard's 0.1, which diverges with Adam.
"""Neural Fictitious Self-Play (NFSP) trainer.

Each learner keeps two networks:

* a **best response**: a DQN (see :mod:`tabletop_rl.algos.dqn`) trained by
  reinforcement learning on every transition the learner plays, and
* an **average policy**: trained by supervised learning to imitate the actions
  the learner took while playing its best response, stored in a reservoir
  buffer so every past best response is sampled uniformly.

At the start of each game, each learner seat plays its best response with
probability ``anticipatory_param`` and its average policy otherwise. The
average policy approximates an equilibrium, so it is the playable policy in
checkpoints. It is stochastic, and is evaluated by sampling.

Reference: Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in
Imperfect-Information Games", 2016 (arXiv:1603.01121).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from tabletop_rl.algos.dqn import DQNLearner
from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.seat_base import ReservoirBuffer, SeatLearner, q_values
from tabletop_rl.core.spaces import collate

BEST_RESPONSE, AVERAGE_POLICY = 1, 0


@register_trainer("nfsp")
class NFSPTrainer(SeatLearner):
    """NFSP: one learner per seat (RLCard default) or one shared."""

    uses_live_games = False

    algo_name = "nfsp"
    eval_temperature = 1.0
    default_model = {"critic": None}

    def __init__(self, make_game, reservoir_buffer_capacity: int = 20000, anticipatory_param: float = 0.1,
                 batch_size: int = 256, train_every: int = 1, rl_learning_rate: float = 1e-4,
                 sl_learning_rate: float = 0.005, min_buffer_size_to_learn: int = 100,
                 q_model: Optional[dict[str, Any]] = None, q_replay_memory_size: int = 20000,
                 q_replay_memory_init_size: int = 100, q_update_target_every: int = 1000, q_discount: float = 0.99,
                 q_epsilon_start: float = 0.06, q_epsilon_end: float = 0.0, q_epsilon_decay_steps: int = int(1e6),
                 q_batch_size: int = 32, q_train_every: int = 1, max_grad_norm: Optional[float] = None,
                 **kw: Any) -> None:
        super().__init__(make_game, **kw)
        self.anticipatory_param = float(anticipatory_param)
        self.batch_size, self.train_every = int(batch_size), max(1, int(train_every))
        self.min_buffer_size_to_learn = int(min_buffer_size_to_learn)
        self.max_grad_norm = max_grad_norm
        self._hp = dict(reservoir_buffer_capacity=reservoir_buffer_capacity, anticipatory_param=anticipatory_param,
                        batch_size=batch_size, train_every=train_every, rl_learning_rate=rl_learning_rate,
                        sl_learning_rate=sl_learning_rate, min_buffer_size_to_learn=min_buffer_size_to_learn,
                        q_model=q_model, q_discount=q_discount)
        self.sl_optimizers = [torch.optim.Adam(m.parameters(), lr=sl_learning_rate) for m in self.models]
        self.reservoirs = [ReservoirBuffer(reservoir_buffer_capacity, self.rng) for _ in self.models]
        q_nets = self.build_policy_models(dict(q_model) if q_model else None)
        self.rl = [DQNLearner(q.to(self.device), self.spec, self.device, self.rng, lr=rl_learning_rate,
                              replay_memory_size=q_replay_memory_size, replay_memory_init_size=q_replay_memory_init_size,
                              update_target_every=q_update_target_every, discount=q_discount,
                              epsilon_start=q_epsilon_start, epsilon_end=q_epsilon_end,
                              epsilon_decay_steps=q_epsilon_decay_steps, batch_size=q_batch_size,
                              train_every=q_train_every, max_grad_norm=max_grad_norm) for q in q_nets]
        self.total_t = [0] * self.num_learners
        self.modes: dict[tuple[int, int], int] = {}
        self.finish_init()

    def bind_envs(self, num_envs: int) -> None:
        self.modes = {}

    def on_episode_start(self, env, learner_seats):
        for s in range(self.num_players):
            self.modes[(env, s)] = BEST_RESPONSE if self.rng.random() < self.anticipatory_param else AVERAGE_POLICY

    def begin_collect(self) -> None:
        self._rl_losses: list[float] = []
        self._sl_losses: list[float] = []

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        k = self.learner_of(seat)
        acts = np.zeros(len(idxs), dtype=np.int64)
        br = np.array([self.modes.get((i, seat), AVERAGE_POLICY) == BEST_RESPONSE for i in idxs])
        if br.any():
            sel = np.flatnonzero(br)
            lr = self.rl[k]
            lr.q.eval()
            with torch.no_grad():
                q = lr.qs(lr.q, [obs[j] for j in sel], masks[sel]).cpu().numpy()
            a = self.epsilon_greedy(q, masks[sel], lr.epsilon)
            acts[sel] = a
            for j, act in zip(sel, a):
                self.reservoirs[k].add((obs[j], masks[j], int(act)))
        if (~br).any():
            sel = np.flatnonzero(~br)
            m = self.models[k]
            m.eval()
            o, mk = self.batch([obs[j] for j in sel], masks[sel])
            with torch.no_grad():
                acts[sel] = self.sample_policy(m(o, None, mk).logits)
        return acts, None

    def train_sl(self, k: int) -> Optional[float]:
        buf = self.reservoirs[k]
        if len(buf) < self.batch_size or len(buf) < self.min_buffer_size_to_learn:
            return None
        batch = buf.sample(self.batch_size)
        o, mk = self.batch([b[0] for b in batch], np.stack([b[1] for b in batch]))
        a = torch.as_tensor([b[2] for b in batch], device=self.device)
        m = self.models[k]
        m.train()
        loss = -F.log_softmax(m(o, None, mk).logits, -1).gather(1, a[:, None]).mean()
        self.sl_optimizers[k].zero_grad()
        loss.backward()
        if self.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(m.parameters(), self.max_grad_norm)
        self.sl_optimizers[k].step()
        m.eval()
        return float(loss.item())

    def emit(self, t) -> None:
        k = self.learner_of(t.seat)
        loss = self.rl[k].feed(t.obs, t.action, self.reward(t, self.rl[k].discount), t.next_obs, t.next_mask, t.done)
        if loss is not None:
            self._rl_losses.append(loss)
        self.total_t[k] += 1
        if self.total_t[k] % self.train_every == 0:
            sl = self.train_sl(k)
            if sl is not None:
                self._sl_losses.append(sl)

    def end_collect(self) -> dict[str, float]:
        return {"rl_loss": float(np.mean(self._rl_losses)) if self._rl_losses else 0.0,
                "sl_loss": float(np.mean(self._sl_losses)) if self._sl_losses else 0.0,
                "epsilon": self.rl[0].epsilon, "steps": float(self.total_steps),
                "reservoir": float(sum(len(r) for r in self.reservoirs))}

    def trainer_state(self):
        return {"q_nets": [l.q.state_dict() for l in self.rl], "learners": [l.state() for l in self.rl],
                "sl_optimizers": [o.state_dict() for o in self.sl_optimizers], "total_t": list(self.total_t)}

    def load_trainer_state(self, state, policies):
        super().load_trainer_state(state, policies)
        for l, sd, s in zip(self.rl, state.get("q_nets", []), state.get("learners", [])):
            l.q.load_state_dict(sd)
            l.load_state(s)
        for o, s in zip(self.sl_optimizers, state.get("sl_optimizers", [])):
            o.load_state_dict(s)
        self.total_t = list(state.get("total_t", self.total_t))

    def hparams(self):
        return {**super().hparams(), **self._hp}
