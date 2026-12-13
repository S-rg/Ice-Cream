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

Changed for this library: the Q-network is any registered flat-observation
model (its masked logits are the Q-values) instead of RLCard's fixed tanh MLP;
the replay memory is a preallocated ring buffer instead of a Python list; data
comes from a batch of games through :class:`MultiSeatCollector` with one
learner per seat (or one shared); optional gradient clipping; checkpoints use
this library's format and do not include the replay memory, so a resumed
run refills it to ``replay_memory_init_size`` before training resumes.

Reference: Mnih et al., "Human-level control through deep reinforcement
learning", Nature 2015; van Hasselt et al., "Deep Reinforcement Learning with
Double Q-learning", AAAI 2016.
"""

from __future__ import annotations

import copy
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from icecream import ActionLayout, RuleConfig
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.seat_base import SeatTrainerBase
from icecream_rl.models.base import PolicyNet
from icecream_rl.rollout.multiseat import SeatTransition


def masked_logits(
    model: PolicyNet, obs: np.ndarray, masks: np.ndarray, device: torch.device
) -> torch.Tensor:
    out = model(
        torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device),
        state=None,
        mask=torch.as_tensor(masks, dtype=torch.bool, device=device),
        privileged=None,
    )
    return out.logits


class ReplayMemory:
    """Fixed-size FIFO of transitions (RLCard's ``Memory``, as arrays)."""

    def __init__(self, capacity: int, obs_dim: int, num_actions: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_mask = np.zeros((capacity, num_actions), dtype=bool)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=bool)
        self.size = 0
        self._pos = 0

    def __len__(self) -> int:
        return self.size

    def save(self, t: SeatTransition) -> None:
        i = self._pos
        self.obs[i] = t.obs
        self.action[i] = t.action
        self.reward[i] = t.reward
        self.done[i] = t.done
        if t.done or t.next_obs is None:
            self.next_obs[i] = 0.0
            self.next_mask[i] = False
        else:
            self.next_obs[i] = t.next_obs
            self.next_mask[i] = t.next_mask
        self._pos = (self._pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        idx = rng.choice(self.size, size=batch_size, replace=False)
        return (
            self.obs[idx], self.action[idx], self.reward[idx],
            self.next_obs[idx], self.next_mask[idx], self.done[idx],
        )


class DQNLearner:
    """One Q-network with its target network, optimizer and replay memory."""

    def __init__(
        self,
        q_net: PolicyNet,
        num_actions: int,
        obs_dim: int,
        device: torch.device,
        rng: np.random.Generator,
        lr: float = 5e-5,
        replay_memory_size: int = 20000,
        replay_memory_init_size: int = 100,
        update_target_every: int = 1000,
        discount: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_steps: int = 20000,
        batch_size: int = 32,
        train_every: int = 1,
        max_grad_norm: Optional[float] = None,
    ) -> None:
        self.q = q_net
        self.target = copy.deepcopy(q_net)
        self.target.eval()
        self.device = device
        self.rng = rng
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.memory = ReplayMemory(replay_memory_size, obs_dim, num_actions)
        self.replay_memory_init_size = replay_memory_init_size
        self.update_target_every = update_target_every
        self.discount = discount
        self.epsilons = np.linspace(epsilon_start, epsilon_end, max(1, epsilon_decay_steps))
        self.batch_size = batch_size
        self.train_every = max(1, train_every)
        self.max_grad_norm = max_grad_norm
        self.total_t = 0  # transitions fed
        self.train_t = 0  # gradient updates

    @property
    def epsilon(self) -> float:
        return float(self.epsilons[min(self.total_t, len(self.epsilons) - 1)])

    def act(self, obs: np.ndarray, masks: np.ndarray, greedy: bool = False) -> np.ndarray:
        """Epsilon-greedy over legal actions (RLCard ``step``); greedy for evaluation."""
        self.q.eval()
        with torch.no_grad():
            q = masked_logits(self.q, obs, masks, self.device).cpu().numpy()
        eps = 0.0 if greedy else self.epsilon
        actions = np.zeros(len(obs), dtype=np.int64)
        for k in range(len(obs)):
            legal = np.flatnonzero(masks[k])
            if eps > 0 and self.rng.random() < eps:
                actions[k] = legal[int(self.rng.integers(0, len(legal)))]
            else:
                actions[k] = legal[int(np.argmax(q[k, legal]))]
        return actions

    def feed(self, t: SeatTransition) -> Optional[float]:
        """Store a transition and train when due (RLCard ``feed``)."""
        self.memory.save(t)
        self.total_t += 1
        tmp = self.total_t - self.replay_memory_init_size
        # Gate on the memory actually held, not only on transitions fed: a
        # resumed run restores total_t but starts with an empty memory (it is
        # not checkpointed), and must refill it before training again.
        warm = len(self.memory) >= max(self.batch_size, self.replay_memory_init_size)
        if tmp >= 0 and tmp % self.train_every == 0 and warm:
            return self.train()
        return None

    def train(self) -> float:
        obs, action, reward, next_obs, next_mask, done = self.memory.sample(
            self.batch_size, self.rng
        )
        with torch.no_grad():
            # Double DQN: pick the best legal next action with the online network...
            self.q.eval()
            q_next = masked_logits(self.q, next_obs, next_mask, self.device)
            best = q_next.argmax(dim=1)
            # ...and evaluate it with the target network.
            q_next_target = masked_logits(self.target, next_obs, next_mask, self.device)
            q_best = q_next_target.gather(1, best.unsqueeze(1)).squeeze(1)
            not_done = torch.as_tensor(~done, dtype=torch.float32, device=self.device)
            y = torch.as_tensor(reward, device=self.device) + not_done * self.discount * q_best

        self.q.train()
        q_all = masked_logits(
            self.q, obs, np.ones((len(obs), next_mask.shape[1]), dtype=bool), self.device
        )
        q_sa = q_all.gather(1, torch.as_tensor(action, device=self.device).unsqueeze(1)).squeeze(1)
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
        return {
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_t": self.total_t,
            "train_t": self.train_t,
        }

    def load_state(self, s: dict[str, Any]) -> None:
        self.target.load_state_dict(s["target"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.total_t = int(s["total_t"])
        self.train_t = int(s["train_t"])


DQN_DEFAULTS = dict(
    lr=5e-5,
    replay_memory_size=20000,
    replay_memory_init_size=100,
    update_target_every=1000,
    discount=0.99,
    epsilon_start=1.0,
    epsilon_end=0.1,
    epsilon_decay_steps=20000,
    batch_size=32,
    train_every=1,
    max_grad_norm=None,
)


@register_trainer("dqn")
class DQNTrainer(SeatTrainerBase):
    """Double DQN in self-play: one Q-network per seat (RLCard default) or one shared."""

    algo_name = "dqn"

    def __init__(
        self,
        model: Any,
        rules: Optional[RuleConfig] = None,
        shared_policy: bool = False,
        num_envs: int = 16,
        rollout_steps: int = 32,
        lr: float = 5e-5,
        replay_memory_size: int = 20000,
        replay_memory_init_size: int = 100,
        update_target_every: int = 1000,
        discount: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_steps: int = 20000,
        batch_size: int = 32,
        train_every: int = 1,
        max_grad_norm: Optional[float] = None,
        device: str = "cpu",
        model_cfg: Optional[dict[str, Any]] = None,
        seat_model_cfgs: Optional[Sequence[dict[str, Any]]] = None,
        max_total_steps: int = 100_000,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            model, rules, shared_policy, num_envs, rollout_steps, device,
            model_cfg, seat_model_cfgs, max_total_steps, seed,
        )
        self.hparams = dict(
            lr=lr, replay_memory_size=replay_memory_size,
            replay_memory_init_size=replay_memory_init_size,
            update_target_every=update_target_every, discount=discount,
            epsilon_start=epsilon_start, epsilon_end=epsilon_end,
            epsilon_decay_steps=epsilon_decay_steps, batch_size=batch_size,
            train_every=train_every, max_grad_norm=max_grad_norm,
            num_envs=num_envs, rollout_steps=rollout_steps,
        )
        layout = ActionLayout(self.rules.num_players, self.rules.max_slots)
        rng = np.random.default_rng(seed)
        learner_kw = {k: v for k, v in self.hparams.items() if k in DQN_DEFAULTS}
        self.learners = [
            DQNLearner(m, layout.total_actions, self.obs_dim, self.device, rng, **learner_kw)
            for m in self.models
        ]

    def begin_collect(self) -> None:
        self._losses: list[list[float]] = [[] for _ in self.learners]

    def policy_fn(self, seat, idxs, obs, masks, infos):
        return self.learners[self.learner_of(seat)].act(obs, masks), None

    def emit(self, t: SeatTransition) -> None:
        k = self.learner_of(t.seat)
        loss = self.learners[k].feed(t)
        if loss is not None:
            self._losses[k].append(loss)

    def end_collect(self) -> dict[str, float]:
        losses = self._losses
        all_losses = [x for ls in losses for x in ls]
        metrics: dict[str, float] = {
            "loss": float(np.mean(all_losses)) if all_losses else 0.0,
            "epsilon": self.learners[0].epsilon,
            "lr": self.learners[0].optimizer.param_groups[0]["lr"],
            "steps": float(self.total_steps),
        }
        for k, ls in enumerate(losses):
            if ls:
                metrics[f"p{k}_q_loss"] = float(np.mean(ls))
        metrics.update(self.seat_reward_metrics())
        return metrics

    def save_checkpoint(self, path: str):
        return self._save(
            path, self.hparams, {"learners": [l.state() for l in self.learners]}
        )

    def load_checkpoint(self, path: str) -> None:
        ckpt = self._load(path)
        for l, s in zip(self.learners, ckpt.get("learners", [])):
            l.load_state(s)
