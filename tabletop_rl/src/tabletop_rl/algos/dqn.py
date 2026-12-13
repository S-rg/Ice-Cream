"""Deep Q-Network (double DQN) trainer.

Adapted from RLCard's ``rlcard/agents/dqn_agent.py``
(https://github.com/datamllab/rlcard), which is itself derived from
https://github.com/dennybritz/reinforcement-learning/blob/master/DQN/dqn.py.
The original notice is reproduced below as the MIT license requires.

    Copyright (c) 2019 Matthew Judell
    Copyright (c) 2019 DATA Lab at Texas A&M University
    Copyright (c) 2016 Denny Britz

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Kept from RLCard: the hyperparameters and their defaults, the linear epsilon
schedule over fed transitions, training every ``train_every`` transitions once
``replay_memory_init_size`` have been stored, double-DQN targets with illegal
next actions masked out, MSE loss, Adam, and the target-network copy every
``update_target_every`` updates.

Changed for this library: the Q-network is any network built from the
``model`` config (its ``q`` critic head if it has one, otherwise its actor
logits are the Q-values) instead of RLCard's fixed tanh MLP; observations are
any space; data comes from a batch of games through the multi-seat collector,
with one learner per seat (or one shared) and opponents from any opponent
provider; a decision's next state is the same player's next decision; optional
gradient clipping; checkpoints use this library's format and do not include the
replay memory, so a resumed run refills it before training resumes.

Reference: Mnih et al., "Human-level control through deep reinforcement
learning", Nature 2015; van Hasselt et al., "Deep Reinforcement Learning with
Double Q-learning", AAAI 2016.
"""

from __future__ import annotations

import copy
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.seat_base import ReplayMemory, SeatLearner, q_values
from tabletop_rl.core.spaces import collate
from tabletop_rl.nn.base import PolicyNet


class DQNLearner:
    """One Q-network with its target network, optimizer and replay memory."""

    def __init__(self, q_net: PolicyNet, spec: Any, device: torch.device, rng: np.random.Generator,
                 lr: float = 5e-5, replay_memory_size: int = 20000, replay_memory_init_size: int = 100,
                 update_target_every: int = 1000, discount: float = 0.99, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.1, epsilon_decay_steps: int = 20000, batch_size: int = 32,
                 train_every: int = 1, max_grad_norm: Optional[float] = None) -> None:
        self.q = q_net
        self.target = copy.deepcopy(q_net).eval()
        self.spec = spec
        self.device = device
        self.rng = rng
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.memory = ReplayMemory(replay_memory_size)
        self.replay_memory_init_size = int(replay_memory_init_size)
        self.update_target_every = int(update_target_every)
        self.discount = float(discount)
        self.epsilons = np.linspace(epsilon_start, epsilon_end, max(1, int(epsilon_decay_steps)))
        self.batch_size = int(batch_size)
        self.train_every = max(1, int(train_every))
        self.max_grad_norm = max_grad_norm
        self.total_t = 0
        self.train_t = 0

    @property
    def epsilon(self) -> float:
        return float(self.epsilons[min(self.total_t, len(self.epsilons) - 1)])

    def qs(self, net: PolicyNet, obs: list[Any], masks: np.ndarray, masked: bool = True) -> torch.Tensor:
        return q_values(net, collate(self.spec.obs_space, obs, self.device),
                        torch.as_tensor(masks, dtype=torch.bool, device=self.device), masked)

    def feed(self, obs, action: int, reward: float, next_obs, next_mask, done: bool) -> Optional[float]:
        self.memory.add((obs, int(action), float(reward), next_obs, next_mask, bool(done)))
        self.total_t += 1
        tmp = self.total_t - self.replay_memory_init_size
        warm = len(self.memory) >= max(self.batch_size, self.replay_memory_init_size)
        if tmp >= 0 and tmp % self.train_every == 0 and warm:
            return self.train()
        return None

    def train(self) -> float:
        batch = self.memory.sample(self.batch_size, self.rng)
        obs = [b[0] for b in batch]
        action = torch.as_tensor([b[1] for b in batch], device=self.device)
        reward = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        done = np.asarray([b[5] for b in batch])
        A = self.spec.num_actions
        next_obs = [b[3] if not b[5] else b[0] for b in batch]
        next_mask = np.stack([b[4] if not b[5] else np.ones(A, dtype=bool) for b in batch])
        with torch.no_grad():
            self.q.eval()
            best = self.qs(self.q, next_obs, next_mask).argmax(1)
            q_best = self.qs(self.target, next_obs, next_mask).gather(1, best[:, None]).squeeze(1)
            not_done = torch.as_tensor(~done, dtype=torch.float32, device=self.device)
            y = reward + not_done * self.discount * q_best
        self.q.train()
        q_sa = self.qs(self.q, obs, np.ones((len(obs), A), dtype=bool), masked=False).gather(
            1, action[:, None]).squeeze(1)
        loss = nn.functional.mse_loss(q_sa, y)
        self.optimizer.zero_grad()
        loss.backward()
        if self.max_grad_norm:
            nn.utils.clip_grad_norm_(self.q.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.q.eval()
        if self.train_t % self.update_target_every == 0:
            self.target.load_state_dict(self.q.state_dict())
        self.train_t += 1
        return float(loss.item())

    def state(self) -> dict[str, Any]:
        return {"target": self.target.state_dict(), "optimizer": self.optimizer.state_dict(),
                "total_t": self.total_t, "train_t": self.train_t}

    def load_state(self, s: dict[str, Any]) -> None:
        self.target.load_state_dict(s["target"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.total_t, self.train_t = int(s["total_t"]), int(s["train_t"])


DQN_DEFAULTS = dict(lr=5e-5, replay_memory_size=20000, replay_memory_init_size=100, update_target_every=1000,
                    discount=0.99, epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=20000, batch_size=32,
                    train_every=1, max_grad_norm=None)


@register_trainer("dqn")
class DQNTrainer(SeatLearner):
    """Double DQN: one Q-network per seat (RLCard default) or one shared."""

    uses_live_games = False

    algo_name = "dqn"
    eval_temperature = 0.0

    def __init__(self, make_game, **kw: Any) -> None:
        dqn_kw = {k: kw.pop(k) for k in list(kw) if k in DQN_DEFAULTS}
        super().__init__(make_game, **kw)
        self.dqn_hparams = {**DQN_DEFAULTS, **dqn_kw}
        self.learners = [DQNLearner(m, self.spec, self.device, self.rng, **self.dqn_hparams) for m in self.models]
        self._losses: list[list[float]] = [[] for _ in self.learners]
        self.finish_init()

    def begin_collect(self) -> None:
        self._losses = [[] for _ in self.learners]

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        lr = self.learners[self.learner_of(seat)]
        lr.q.eval()
        with torch.no_grad():
            q = lr.qs(lr.q, obs, masks).cpu().numpy()
        return self.epsilon_greedy(q, masks, lr.epsilon), None

    def emit(self, t) -> None:
        k = self.learner_of(t.seat)
        loss = self.learners[k].feed(t.obs, t.action, self.reward(t, self.learners[k].discount), t.next_obs,
                                     t.next_mask, t.done)
        if loss is not None:
            self._losses[k].append(loss)

    def end_collect(self) -> dict[str, float]:
        all_l = [x for ls in self._losses for x in ls]
        m = {"loss": float(np.mean(all_l)) if all_l else 0.0, "epsilon": self.learners[0].epsilon,
             "steps": float(self.total_steps)}
        for k, ls in enumerate(self._losses):
            if ls and len(self._losses) > 1:
                m[f"seat{k}/q_loss"] = float(np.mean(ls))
        return m

    def trainer_state(self):
        return {"learners": [l.state() for l in self.learners]}

    def load_trainer_state(self, state, policies):
        super().load_trainer_state(state, policies)
        for l, s in zip(self.learners, state.get("learners", [])):
            l.load_state(s)

    def hparams(self):
        return {**super().hparams(), **self.dqn_hparams}
