"""Tabular Q-learning over the abstract state used by :class:`TabularQAgent`.

The state is coarse: (phase, own expected score, best opponent expected score,
drawn card), so the table stays small and learns quickly, at the cost of
ignoring most of what a player knows. Updates are one-step Q-learning on each
seat's own decisions, ``Q(s,a) += lr * (r + gamma * max_a' Q(s',a') - Q(s,a))``,
with the next state being the seat's next decision. One table is shared by
every seat, since the abstraction is already relative to the seat.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np
import torch

from icecream import (
    ACTION_LAYOUT_VERSION,
    INFOSET_SCHEMA_VERSION,
    ActionLayout,
    RuleConfig,
    __version__ as icecream_ver,
)
from icecream_rl.agents.tabular import TabularQAgent
from icecream_rl.algos.base import CheckpointManifest, Trainer, check_flat_obs_version
from icecream_rl.algos.registry import register_trainer
from icecream_rl.rollout.multiseat import MultiSeatCollector, SeatTransition


def table_to_lists(table: dict[tuple, np.ndarray]) -> list[list[Any]]:
    return [[[int(x) for x in k], v.tolist()] for k, v in table.items()]


def table_from_lists(rows: list[list[Any]]) -> dict[tuple, np.ndarray]:
    return {tuple(k): np.array(v, dtype=np.float32) for k, v in rows}


@register_trainer("tabular_q")
class TabularQTrainer(Trainer):
    uses_model = False
    algo_name = "tabular_q"

    def __init__(
        self,
        model: Any = None,
        rules: Optional[RuleConfig] = None,
        num_envs: int = 16,
        rollout_steps: int = 32,
        lr: float = 0.1,
        gamma: float = 1.0,
        epsilon: float = 0.1,
        seed: Optional[int] = None,
        device: str = "cpu",
        max_total_steps: int = 0,
    ) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.num_players = self.rules.num_players
        self.num_actions = ActionLayout(self.rules.num_players, self.rules.max_slots).total_actions
        self.rollout_steps = rollout_steps
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.keyer = TabularQAgent()
        self.q_table: dict[tuple, np.ndarray] = {}
        self.collector = MultiSeatCollector(self.rules, num_envs, obs_view=None, seed=seed)
        self.total_steps = 0

    def set_league(self, league: Any) -> None:
        self.collector.set_league(league)

    @property
    def recent_actions(self) -> list[list[int]]:
        return self.collector.recent_actions

    def _q(self, key: tuple) -> np.ndarray:
        q = self.q_table.get(key)
        return q if q is not None else np.zeros(self.num_actions, dtype=np.float32)

    def _act(self, infos: list, masks: np.ndarray) -> np.ndarray:
        actions = np.zeros(len(infos), dtype=np.int64)
        for k, (info, mask) in enumerate(zip(infos, masks)):
            legal = np.flatnonzero(mask)
            if self.rng.random() < self.epsilon:
                actions[k] = legal[int(self.rng.integers(0, len(legal)))]
                continue
            q = self._q(self.keyer.state_key(info))[legal]
            best = np.flatnonzero(q == q.max())
            actions[k] = legal[best[int(self.rng.integers(0, len(best)))]]
        return actions

    def _update(self, t: SeatTransition) -> float:
        key = self.keyer.state_key(t.info)
        q = self.q_table.setdefault(key, np.zeros(self.num_actions, dtype=np.float32))
        target = t.reward
        if not t.done:
            legal = np.flatnonzero(t.next_mask)
            target += self.gamma * float(self._q(self.keyer.state_key(t.next_info))[legal].max())
        td = target - q[t.action]
        q[t.action] += self.lr * td
        return float(td * td)

    # Learner interface (see SeatTrainerBase): one shared table, any seat.

    def learner_of(self, seat: int) -> int:
        return 0

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        pass

    def bind_envs(self, num_envs: int, game_of: Any = None) -> None:
        pass

    def begin_collect(self) -> None:
        self._errs: list[float] = []

    def policy_fn(self, seat, idxs, obs, masks, infos):
        return self._act(infos, masks), None

    def emit(self, t: SeatTransition) -> None:
        self._errs.append(self._update(t))

    def end_collect(self) -> dict[str, float]:
        errs = self._errs
        metrics = {
            "loss": float(np.mean(errs)) if errs else 0.0,
            "states": float(len(self.q_table)),
            "steps": float(self.total_steps),
        }
        for p in range(self.num_players):
            r = self.collector.mean_recent_reward(p)
            if r is not None:
                metrics[f"p{p}_reward"] = r
        return metrics

    def train_step(self) -> dict[str, float]:
        self.begin_collect()
        before = self.collector.total_steps
        self.collector.collect(self.rollout_steps, self.policy_fn, self.emit)
        self.total_steps += self.collector.total_steps - before
        return self.end_collect()

    def eval_agents(self) -> tuple[list[Any], list[str]]:
        agent = TabularQAgent(epsilon=0.0)
        agent.q_table = self.q_table
        return [agent], ["policy"]

    def snapshot_agents(self) -> list[Any]:
        agent = TabularQAgent(epsilon=0.0)
        agent.q_table = {k: v.copy() for k, v in self.q_table.items()}
        return [agent]

    def save_checkpoint(self, path: str) -> CheckpointManifest:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        manifest = CheckpointManifest(
            model_name="TabularQAgent",
            config={},
            obs_view="raw",
            icecream_version=icecream_ver,
            action_layout_version=ACTION_LAYOUT_VERSION,
            infoset_schema_version=INFOSET_SCHEMA_VERSION,
            rules_hash=self.rules.rule_hash(),
            total_steps=self.total_steps,
            algo_name=self.algo_name,
            hparams={"lr": self.lr, "gamma": self.gamma, "epsilon": self.epsilon},
        )
        torch.save(
            {"manifest": manifest.to_dict(), "tables": {"q": table_to_lists(self.q_table)}},
            path,
        )
        return manifest

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        m = ckpt["manifest"]
        check_flat_obs_version(m)
        if m.get("algo_name") != self.algo_name:
            raise ValueError(f"{path} is not a tabular_q checkpoint")
        if m.get("rules_hash") != self.rules.rule_hash():
            raise ValueError("tabular_q checkpoint was trained under different rules")
        self.q_table = table_from_lists(ckpt["tables"]["q"])
        self.total_steps = int(m.get("total_steps", 0))
