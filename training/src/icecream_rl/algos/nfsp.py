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
# (https://github.com/datamllab/rlcard) for the Ice Cream training library.
# Changes: the average-policy network and the inner Q-network are any registered
# flat-observation models instead of fixed MLPs; the average policy's softmax
# is taken over legal actions only; data comes from a batch of games via
# MultiSeatCollector with the best-response/average-policy mode sampled per
# seat per game; the reservoir buffer is a preallocated array that stores the
# action index (equivalent to RLCard's one-hot action probabilities); and
# checkpoints use this library's format without the replay/reservoir buffers
# (both refill before training resumes); and rl_learning_rate defaults to 1e-4
# rather than RLCard's 0.1, which diverges with Adam.
"""Neural Fictitious Self-Play (NFSP) trainer.

Each learner keeps two networks:

* a **best response**: a DQN (see :mod:`icecream_rl.algos.dqn`) trained by
  reinforcement learning on every transition the learner plays, and
* an **average policy**: trained by supervised learning to imitate the actions
  the learner took while playing its best response, stored in a reservoir
  buffer so every past best response is sampled uniformly.

At the start of each game, each learner seat plays its best response with
probability ``anticipatory_param`` and its average policy otherwise. The
average policy is what approximates an equilibrium, so it is what checkpoints
expose as the playable policy (``ckpt:PATH#seatN``). It is a stochastic policy:
evaluate it with ``--temperature 1``.

Reference: Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in
Imperfect-Information Games", 2016 (arXiv:1603.01121).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from icecream import ActionLayout, RuleConfig
from icecream_rl.algos.dqn import DQNLearner, masked_logits
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.seat_base import SeatTrainerBase, as_model_list
from icecream_rl.models.registry import build_model
from icecream_rl.rollout.multiseat import SeatTransition

BEST_RESPONSE = 1
AVERAGE_POLICY = 0


class ReservoirBuffer:
    """Uniform sample over every element ever added (reservoir sampling)."""

    def __init__(self, capacity: int, obs_dim: int, num_actions: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.mask = np.zeros((capacity, num_actions), dtype=bool)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.size = 0
        self.add_calls = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs: np.ndarray, mask: np.ndarray, action: int, rng: np.random.Generator) -> None:
        if self.size < self.capacity:
            idx = self.size
            self.size += 1
        else:
            idx = int(rng.integers(0, self.add_calls + 1))
        if idx < self.capacity:
            self.obs[idx] = obs
            self.mask[idx] = mask
            self.action[idx] = action
        self.add_calls += 1

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        if self.size < n:
            raise ValueError(f"{n} elements could not be sampled from size {self.size}")
        idx = rng.choice(self.size, size=n, replace=False)
        return self.obs[idx], self.mask[idx], self.action[idx]


@register_trainer("nfsp")
class NFSPTrainer(SeatTrainerBase):
    """NFSP self-play: one learner per seat (RLCard default) or one shared."""

    algo_name = "nfsp"
    eval_temperature = 1.0  # the average policy is stochastic

    def __init__(
        self,
        model: Any,
        rules: Optional[RuleConfig] = None,
        shared_policy: bool = False,
        num_envs: int = 16,
        rollout_steps: int = 32,
        reservoir_buffer_capacity: int = 20000,
        anticipatory_param: float = 0.1,
        batch_size: int = 256,
        train_every: int = 1,
        rl_learning_rate: float = 1e-4,  # RLCard uses 0.1, which diverges with Adam
        sl_learning_rate: float = 0.005,
        min_buffer_size_to_learn: int = 100,
        q_model: Optional[dict[str, Any]] = None,
        q_replay_memory_size: int = 20000,
        q_replay_memory_init_size: int = 100,
        q_update_target_every: int = 1000,
        q_discount: float = 0.99,
        q_epsilon_start: float = 0.06,
        q_epsilon_end: float = 0.0,
        q_epsilon_decay_steps: int = int(1e6),
        q_batch_size: int = 32,
        q_train_every: int = 1,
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
        self.rng = np.random.default_rng(seed)
        self.anticipatory_param = anticipatory_param
        self.batch_size = batch_size
        self.train_every = max(1, train_every)
        self.min_buffer_size_to_learn = min_buffer_size_to_learn
        self.max_grad_norm = max_grad_norm
        self.hparams = dict(
            reservoir_buffer_capacity=reservoir_buffer_capacity,
            anticipatory_param=anticipatory_param, batch_size=batch_size,
            train_every=train_every, rl_learning_rate=rl_learning_rate,
            sl_learning_rate=sl_learning_rate,
            min_buffer_size_to_learn=min_buffer_size_to_learn, q_model=q_model,
            q_replay_memory_size=q_replay_memory_size,
            q_replay_memory_init_size=q_replay_memory_init_size,
            q_update_target_every=q_update_target_every, q_discount=q_discount,
            q_epsilon_start=q_epsilon_start, q_epsilon_end=q_epsilon_end,
            q_epsilon_decay_steps=q_epsilon_decay_steps, q_batch_size=q_batch_size,
            q_train_every=q_train_every, num_envs=num_envs, rollout_steps=rollout_steps,
        )

        n_actions = ActionLayout(self.rules.num_players, self.rules.max_slots).total_actions
        # self.models are the average-policy networks (the playable policies).
        self.sl_optimizers = [
            torch.optim.Adam(m.parameters(), lr=sl_learning_rate) for m in self.models
        ]
        self.reservoirs = [
            ReservoirBuffer(reservoir_buffer_capacity, self.obs_dim, n_actions)
            for _ in self.models
        ]

        # Best-response Q-networks: q_model if given, else the same architecture
        # as each learner's average policy, freshly initialized.
        if q_model:
            from icecream_rl.experiments.pipeline import resolve_model_cfg

            q_cfgs = [resolve_model_cfg(dict(q_model), self.rules)] * self.num_learners
        else:
            base = self.seat_model_cfgs or [self.model_cfg] * self.num_learners
            q_cfgs = [dict(c) for c in base[: self.num_learners]]
        q_nets = [build_model(c).to(self.device) for c in q_cfgs]
        self.q_model_cfgs = q_cfgs
        self.rl = [
            DQNLearner(
                q, n_actions, self.obs_dim, self.device, self.rng,
                lr=rl_learning_rate, replay_memory_size=q_replay_memory_size,
                replay_memory_init_size=q_replay_memory_init_size,
                update_target_every=q_update_target_every, discount=q_discount,
                epsilon_start=q_epsilon_start, epsilon_end=q_epsilon_end,
                epsilon_decay_steps=q_epsilon_decay_steps, batch_size=q_batch_size,
                train_every=q_train_every, max_grad_norm=max_grad_norm,
            )
            for q in q_nets
        ]
        self.total_t = [0] * self.num_learners
        self.train_t = [0] * self.num_learners
        # Best-response / average-policy mode per game per seat.
        self.modes = np.zeros((self.num_envs, self.num_players), dtype=np.int8)
        for i in range(self.num_envs):
            self.on_episode_start(i, self.collector.learner_seats(i))

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        # RLCard: sample_episode_policy() at the start of every episode.
        if not hasattr(self, "modes"):
            return  # called from the base constructor before modes exist
        for s in range(self.num_players):
            self.modes[env, s] = (
                BEST_RESPONSE if self.rng.random() < self.anticipatory_param else AVERAGE_POLICY
            )

    def _act(self, seat: int, idxs: list[int], obs: np.ndarray, masks: np.ndarray):
        k = self.learner_of(seat)
        actions = np.zeros(len(idxs), dtype=np.int64)
        br = np.array([self.modes[i, seat] == BEST_RESPONSE for i in idxs])
        if br.any():
            sel = np.flatnonzero(br)
            a = self.rl[k].act(obs[sel], masks[sel])
            actions[sel] = a
            for j, act in zip(sel, a):
                self.reservoirs[k].add(obs[j], masks[j], int(act), self.rng)
        if (~br).any():
            sel = np.flatnonzero(~br)
            m = self.models[k]
            m.eval()
            with torch.no_grad():
                probs = torch.softmax(
                    masked_logits(m, obs[sel], masks[sel], self.device), dim=-1
                ).cpu().numpy()
            for j, p in zip(sel, probs):
                legal = np.flatnonzero(masks[j])
                pl = p[legal] / max(p[legal].sum(), 1e-12)
                actions[j] = legal[int(self.rng.choice(len(legal), p=pl))]
        return actions, None

    def train_sl(self, k: int) -> Optional[float]:
        buf = self.reservoirs[k]
        if len(buf) < self.batch_size or len(buf) < self.min_buffer_size_to_learn:
            return None
        obs, masks, actions = buf.sample(self.batch_size, self.rng)
        m = self.models[k]
        m.train()
        log_probs = F.log_softmax(masked_logits(m, obs, masks, self.device), dim=-1)
        a = torch.as_tensor(actions, device=self.device)
        loss = -log_probs.gather(1, a.unsqueeze(1)).mean()
        opt = self.sl_optimizers[k]
        opt.zero_grad()
        loss.backward()
        if self.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(m.parameters(), self.max_grad_norm)
        opt.step()
        m.eval()
        self.train_t[k] += 1
        return float(loss.item())

    def begin_collect(self) -> None:
        self._rl_losses: list[list[float]] = [[] for _ in self.models]
        self._sl_losses: list[list[float]] = [[] for _ in self.models]

    def policy_fn(self, seat, idxs, obs, masks, infos):
        return self._act(seat, idxs, obs, masks)

    def emit(self, t: SeatTransition) -> None:
        k = self.learner_of(t.seat)
        loss = self.rl[k].feed(t)
        if loss is not None:
            self._rl_losses[k].append(loss)
        self.total_t[k] += 1
        if self.total_t[k] % self.train_every == 0:
            sl = self.train_sl(k)
            if sl is not None:
                self._sl_losses[k].append(sl)

    def bind_envs(self, num_envs: int, game_of: Any = None) -> None:
        # Per-game best-response / average-policy modes, indexed by the driving
        # collector's game index.
        self.modes = np.zeros((num_envs, self.num_players), dtype=np.int8)

    def end_collect(self) -> dict[str, float]:
        rl_losses, sl_losses = self._rl_losses, self._sl_losses
        all_rl = [x for ls in rl_losses for x in ls]
        all_sl = [x for ls in sl_losses for x in ls]
        metrics: dict[str, float] = {
            "loss": float(np.mean(all_sl)) if all_sl else 0.0,
            "rl_loss": float(np.mean(all_rl)) if all_rl else 0.0,
            "sl_loss": float(np.mean(all_sl)) if all_sl else 0.0,
            "epsilon": self.rl[0].epsilon,
            "steps": float(self.total_steps),
        }
        for k in range(len(self.models)):
            if rl_losses[k]:
                metrics[f"p{k}_q_loss"] = float(np.mean(rl_losses[k]))
            if sl_losses[k]:
                metrics[f"p{k}_sl_loss"] = float(np.mean(sl_losses[k]))
            metrics[f"p{k}_samples"] = float(len(self.reservoirs[k]))
        metrics.update(self.seat_reward_metrics())
        return metrics

    def save_checkpoint(self, path: str):
        return self._save(
            path,
            self.hparams,
            {
                "q_models_state_dict": [l.q.state_dict() for l in self.rl],
                "q_model_cfgs": self.q_model_cfgs,
                "learners": [l.state() for l in self.rl],
                "sl_optimizers": [o.state_dict() for o in self.sl_optimizers],
                "total_t": list(self.total_t),
                "train_t": list(self.train_t),
            },
        )

    def load_checkpoint(self, path: str) -> None:
        ckpt = self._load(path)
        for l, sd, s in zip(self.rl, ckpt["q_models_state_dict"], ckpt["learners"]):
            l.q.load_state_dict(sd)
            l.load_state(s)
        for o, s in zip(self.sl_optimizers, ckpt["sl_optimizers"]):
            o.load_state_dict(s)
        self.total_t = list(ckpt.get("total_t", self.total_t))
        self.train_t = list(ckpt.get("train_t", self.train_t))
