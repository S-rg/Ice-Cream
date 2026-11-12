"""Behavioural cloning: train a policy network to copy a teacher agent.

The teacher (any agent spec: ``heuristic`` by default, a search bot, or a
``ckpt:`` policy to distil) plays every seat of ``num_envs`` games. Each of its
decisions becomes a ``(observation, legal mask, action)`` sample in a FIFO
buffer, and the network is trained with cross-entropy over legal actions.

The result is a normal policy checkpoint, so it can be evaluated like any
other or used to warm-start reinforcement learning with ``init_from:`` in an
experiment config.
"""

from __future__ import annotations

import copy
import os
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from icecream import (
    ACTION_LAYOUT_VERSION,
    INFOSET_SCHEMA_VERSION,
    RuleConfig,
    __version__ as icecream_ver,
)
from icecream_rl.agents.registry import build_agent
from icecream_rl.algos.base import CheckpointManifest, Trainer, check_flat_obs_version
from icecream_rl.algos.dqn import masked_logits
from icecream_rl.algos.registry import register_trainer
from icecream_rl.algos.seat_base import check_action_space
from icecream_rl.models.base import PolicyNet
from icecream_rl.rollout.multiseat import MultiSeatCollector, SeatTransition


@register_trainer("imitation")
class ImitationTrainer(Trainer):
    algo_name = "imitation"

    def __init__(
        self,
        model: PolicyNet,
        rules: Optional[RuleConfig] = None,
        teacher: str = "heuristic",
        num_envs: int = 16,
        rollout_steps: int = 32,
        lr: float = 1e-3,
        batch_size: int = 256,
        updates_per_step: int = 4,
        buffer_size: int = 50_000,
        device: str = "cpu",
        model_cfg: Optional[dict[str, Any]] = None,
        max_total_steps: int = 0,
        seed: Optional[int] = None,
    ) -> None:
        self.model = model
        self.rules = rules if rules is not None else RuleConfig()
        self.device = torch.device(device)
        self.model.to(self.device)
        if self.model.obs_view != "flat":
            raise ValueError("ImitationTrainer needs a flat-observation model")
        check_action_space([self.model], self.rules, "policy")
        self.model_cfg = dict(model_cfg or {})
        self.teacher_spec = teacher
        self.teacher = build_agent(teacher)
        self.rollout_steps = rollout_steps
        self.batch_size = batch_size
        self.updates_per_step = updates_per_step
        self.rng = np.random.default_rng(seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.total_steps = 0
        self.hparams = dict(
            teacher=teacher, lr=lr, batch_size=batch_size,
            updates_per_step=updates_per_step, buffer_size=buffer_size,
            num_envs=num_envs, rollout_steps=rollout_steps,
        )

        p = self.rules.num_players
        self._teachers: list[list[Any]] = [[None] * p for _ in range(num_envs)]
        self.collector = MultiSeatCollector(
            self.rules, num_envs, obs_view="flat", seed=seed,
            on_episode_start=self._reset_teachers,
            on_events=self._teachers_observe,
        )
        for i in range(num_envs):
            self._reset_teachers(i, list(range(p)))
        dim = int(np.asarray(self.collector.obs_fn(self.collector.env.infosets()[:1])).shape[-1])
        n_act = self.model.layout.total_actions if hasattr(self.model, "layout") else None
        if n_act is None:
            from icecream import ActionLayout

            n_act = ActionLayout(self.rules.num_players, self.rules.max_slots).total_actions
        self.buf_obs = np.zeros((buffer_size, dim), dtype=np.float32)
        self.buf_mask = np.zeros((buffer_size, n_act), dtype=bool)
        self.buf_act = np.zeros(buffer_size, dtype=np.int64)
        self.buf_size = 0
        self._pos = 0

    @property
    def recent_actions(self) -> list[list[int]]:
        return self.collector.recent_actions

    def _reset_teachers(self, env: int, seats: list[int]) -> None:
        if not hasattr(self, "teacher"):
            return
        for s in range(self.rules.num_players):
            t = copy.copy(self.teacher)
            t.reset(s, self.rules, int(self.rng.integers(0, 2**31 - 1)))
            self._teachers[env][s] = t

    def _teachers_observe(self, env: int, events: list[Any]) -> None:
        for t in self._teachers[env]:
            for ev in events:
                t.observe(ev)

    def _store(self, t: SeatTransition) -> None:
        i = self._pos
        self.buf_obs[i] = t.obs
        self.buf_mask[i] = t.mask
        self.buf_act[i] = t.action
        self._pos = (self._pos + 1) % len(self.buf_act)
        self.buf_size = min(self.buf_size + 1, len(self.buf_act))

    def train_step(self) -> dict[str, float]:
        def policy_fn(seat, idxs, obs, masks, infos):
            acts = [
                self._teachers[i][seat].act_player(info, mask)
                for i, info, mask in zip(idxs, infos, masks)
            ]
            return np.array(acts, dtype=np.int64), None

        before = self.collector.total_steps
        self.collector.collect(self.rollout_steps, policy_fn, self._store)
        self.total_steps += self.collector.total_steps - before

        losses, accs = [], []
        if self.buf_size >= self.batch_size:
            self.model.train()
            for _ in range(self.updates_per_step):
                idx = self.rng.choice(self.buf_size, size=self.batch_size, replace=False)
                logits = masked_logits(self.model, self.buf_obs[idx], self.buf_mask[idx], self.device)
                target = torch.as_tensor(self.buf_act[idx], device=self.device)
                loss = F.cross_entropy(logits, target)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.item()))
                accs.append(float((logits.argmax(1) == target).float().mean().item()))
            self.model.eval()
        return {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "policy_loss": float(np.mean(losses)) if losses else 0.0,
            "accuracy": float(np.mean(accs)) if accs else 0.0,
            "samples": float(self.buf_size),
            "lr": self.optimizer.param_groups[0]["lr"],
            "steps": float(self.total_steps),
        }

    def save_checkpoint(self, path: str) -> CheckpointManifest:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        manifest = CheckpointManifest(
            model_name=self.model.__class__.__name__,
            config=self.model_cfg,
            obs_view=self.model.obs_view,
            icecream_version=icecream_ver,
            action_layout_version=ACTION_LAYOUT_VERSION,
            infoset_schema_version=INFOSET_SCHEMA_VERSION,
            rules_hash=self.rules.rule_hash(),
            total_steps=self.total_steps,
            algo_name=self.algo_name,
            hparams=self.hparams,
        )
        torch.save(
            {
                "manifest": manifest.to_dict(),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        return manifest

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        m = ckpt["manifest"]
        check_flat_obs_version(m)
        if m.get("rules_hash") not in (None, self.rules.rule_hash()):
            raise ValueError("Checkpoint was trained under different rules")
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.total_steps = int(m.get("total_steps", 0))
