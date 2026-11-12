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
# (https://github.com/datamllab/rlcard) for the Ice Cream training library.
# Changes: the multi-process actors, shared-memory buffers and learner threads
# are replaced by in-process collection over a batch of games
# (MultiSeatCollector) feeding per-seat FIFO buffers; a learning step runs
# whenever a seat has unroll_length * batch_size samples, matching RLCard's
# T x B batches; the network is any registered flat-observation model
# (default dmc_mlp, RLCard's DMCNet); checkpoints use this library's format.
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

from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from icecream import RuleConfig
from icecream_rl.algos.dqn import masked_logits
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.seat_base import SeatTrainerBase
from icecream_rl.rollout.multiseat import SeatTransition


@register_trainer("dmc")
class DMCTrainer(SeatTrainerBase):
    """Deep Monte-Carlo with one Q-network per seat (RLCard default)."""

    algo_name = "dmc"

    def __init__(
        self,
        model: Any,
        rules: Optional[RuleConfig] = None,
        shared_policy: bool = False,
        num_envs: int = 16,
        rollout_steps: int = 32,
        exp_epsilon: float = 0.01,
        unroll_length: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.0001,
        alpha: float = 0.99,
        momentum: float = 0.0,
        epsilon: float = 0.00001,
        max_grad_norm: float = 40.0,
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
        self.exp_epsilon = exp_epsilon
        self.samples_per_update = unroll_length * batch_size
        self.max_grad_norm = max_grad_norm
        self.hparams = dict(
            exp_epsilon=exp_epsilon, unroll_length=unroll_length, batch_size=batch_size,
            learning_rate=learning_rate, alpha=alpha, momentum=momentum,
            epsilon=epsilon, max_grad_norm=max_grad_norm,
            num_envs=num_envs, rollout_steps=rollout_steps,
        )
        self.optimizers = [
            torch.optim.RMSprop(
                m.parameters(), lr=learning_rate, momentum=momentum, eps=epsilon, alpha=alpha
            )
            for m in self.models
        ]
        # Decisions of the game in progress, per (env, seat), until it ends.
        self._episode: dict[tuple[int, int], list[tuple[np.ndarray, int]]] = {}
        # Finished, labelled samples waiting for a learning step, per learner.
        self._fifo: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in self.models]

    def _act(self, seat: int, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        m = self.models[self.learner_of(seat)]
        m.eval()
        with torch.no_grad():
            q = masked_logits(m, obs, masks, self.device).cpu().numpy()
        actions = np.zeros(len(obs), dtype=np.int64)
        for k in range(len(obs)):
            legal = np.flatnonzero(masks[k])
            if self.exp_epsilon > 0 and self.rng.random() < self.exp_epsilon:
                actions[k] = legal[int(self.rng.integers(0, len(legal)))]
            else:
                actions[k] = legal[int(np.argmax(q[k, legal]))]
        return actions

    def _q_sa(self, m: Any, obs: torch.Tensor, actions: torch.Tensor, n_actions: int) -> torch.Tensor:
        if hasattr(m, "q_values"):
            return m.q_values(obs, actions)
        mask = torch.ones((obs.shape[0], n_actions), dtype=torch.bool, device=self.device)
        out = m(obs, state=None, mask=mask, privileged=None)
        return out.logits.gather(1, actions.unsqueeze(1)).squeeze(1)

    def _learn(self, k: int) -> float:
        """One RLCard-style learning step on the oldest T x B samples of learner k."""
        batch, self._fifo[k] = (
            self._fifo[k][: self.samples_per_update],
            self._fifo[k][self.samples_per_update:],
        )
        obs = torch.as_tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=self.device)
        act = torch.as_tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        target = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        m = self.models[k]
        m.train()
        values = self._q_sa(m, obs, act, self.model.layout.total_actions)
        loss = ((values - target) ** 2).mean()
        opt = self.optimizers[k]
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), self.max_grad_norm)
        opt.step()
        m.eval()
        return float(loss.item())

    def policy_fn(self, seat, idxs, obs, masks, infos):
        return self._act(seat, obs, masks), None

    def emit(self, t: SeatTransition) -> None:
        key = (t.env, t.seat)
        self._episode.setdefault(key, []).append((t.obs, t.action))
        if t.done:
            # Monte-Carlo target: the seat's final reward, for every decision.
            fifo = self._fifo[self.learner_of(t.seat)]
            for o, a in self._episode.pop(key):
                fifo.append((o, a, float(t.reward)))

    def bind_envs(self, num_envs: int, game_of: Any = None) -> None:
        # Unfinished games belong to the previous collector; drop them.
        self._episode = {}

    def end_collect(self) -> dict[str, float]:
        losses: list[list[float]] = [[] for _ in self.models]
        for k in range(len(self.models)):
            while len(self._fifo[k]) >= self.samples_per_update:
                losses[k].append(self._learn(k))

        all_l = [x for ls in losses for x in ls]
        metrics: dict[str, float] = {
            "loss": float(np.mean(all_l)) if all_l else 0.0,
            "lr": self.optimizers[0].param_groups[0]["lr"],
            "steps": float(self.total_steps),
        }
        for k, ls in enumerate(losses):
            if ls:
                metrics[f"p{k}_loss"] = float(np.mean(ls))
            metrics[f"p{k}_samples"] = float(len(self._fifo[k]))
        metrics.update(self.seat_reward_metrics())
        return metrics

    def save_checkpoint(self, path: str):
        return self._save(
            path, self.hparams, {"optimizers": [o.state_dict() for o in self.optimizers]}
        )

    def load_checkpoint(self, path: str) -> None:
        ckpt = self._load(path)
        for o, s in zip(self.optimizers, ckpt.get("optimizers", [])):
            o.load_state_dict(s)
