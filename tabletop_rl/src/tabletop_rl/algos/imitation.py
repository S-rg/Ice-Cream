"""Behavioural cloning: train a policy network to copy a teacher agent.

The teacher (any agent spec: a search bot such as ``mcts:simulations=200``, a
``ckpt:`` policy to distil, or your own scripted bot via ``pkg.module:factory``)
plays every learner seat. Each of its decisions becomes an
``(observation, legal mask, action)`` sample in a FIFO buffer, and the network is
trained with cross-entropy over legal actions.

The result is a normal policy checkpoint: evaluate it, or warm-start
reinforcement learning from it with ``init_from:`` in an experiment config.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tabletop_rl.agents.base import DecisionContext
from tabletop_rl.agents.registry import build_agent
from tabletop_rl.algos.registry import register_trainer
from tabletop_rl.algos.seat_base import ReplayMemory, SeatLearner


@register_trainer("imitation")
class ImitationTrainer(SeatLearner):
    algo_name = "imitation"
    eval_temperature = 0.0
    default_model = {"critic": None}

    def __init__(self, make_game, teacher: Any = "mcts:simulations=100", lr: float = 1e-3, batch_size: int = 256,
                 updates_per_step: int = 4, buffer_size: int = 50_000, **kw: Any) -> None:
        kw.setdefault("shared_policy", True)
        super().__init__(make_game, **kw)
        self.teacher_spec = teacher
        self.teacher = build_agent(teacher)
        self.batch_size, self.updates_per_step = int(batch_size), int(updates_per_step)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.buffer = ReplayMemory(buffer_size)
        self._hp = dict(teacher=str(teacher), lr=lr, batch_size=batch_size, updates_per_step=updates_per_step,
                        buffer_size=buffer_size)
        self._teachers: dict[tuple[int, int], Any] = {}
        if not self.shared_policy:
            self.optimizers = [torch.optim.Adam(m.parameters(), lr=lr) for m in self.models]
        self.finish_init()

    def bind_envs(self, num_envs: int) -> None:
        self._teachers = {}

    def on_episode_start(self, env, learner_seats):
        for s in range(self.num_players):
            self._teachers.pop((env, s), None)

    def _teacher(self, env: int, seat: int):
        t = self._teachers.get((env, seat))
        if t is None:
            t = self._teachers[(env, seat)] = self.teacher.copy()
            t.reset(seat, self.spec, int(self.rng.integers(0, 2**31 - 1)))
        return t

    def policy_fn(self, seat, idxs, obs, masks, ctx):
        acts = np.zeros(len(idxs), dtype=np.int64)
        for j, i in enumerate(idxs):
            t = self._teacher(i, seat)
            g = ctx.game(i)
            acts[j] = int(t.act(obs[j], masks[j], DecisionContext(seat, self.spec, t.rng,
                                                                    g if t.caps.needs_game else None)))
        return acts, None

    def emit(self, t) -> None:
        self.buffer.add((t.obs, t.mask, int(t.action), self.learner_of(t.seat)))

    def end_collect(self) -> dict[str, float]:
        losses, accs = [], []
        if len(self.buffer) >= self.batch_size:
            for _ in range(self.updates_per_step):
                batch = self.buffer.sample(self.batch_size, self.rng)
                for k, m in enumerate(self.models):
                    rows = [b for b in batch if b[3] == k] if not self.shared_policy else batch
                    if not rows:
                        continue
                    o, mk = self.batch([b[0] for b in rows], np.stack([b[1] for b in rows]))
                    target = torch.as_tensor([b[2] for b in rows], device=self.device)
                    m.train()
                    logits = m(o, None, mk).logits
                    loss = F.cross_entropy(logits, target)
                    opt = self.optimizer if self.shared_policy else self.optimizers[k]
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    m.eval()
                    losses.append(float(loss.item()))
                    accs.append(float((logits.argmax(1) == target).float().mean().item()))
        return {"loss": float(np.mean(losses)) if losses else 0.0, "accuracy": float(np.mean(accs)) if accs else 0.0,
                "samples": float(len(self.buffer)), "steps": float(self.total_steps)}

    def trainer_state(self):
        return {"optimizer": self.optimizer.state_dict()}

    def load_trainer_state(self, state, policies):
        super().load_trainer_state(state, policies)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

    def hparams(self):
        return {**super().hparams(), **self._hp}
