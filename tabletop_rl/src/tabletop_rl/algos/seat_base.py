"""Shared plumbing for trainers that learn from per-seat transitions (DQN, NFSP, DMC).

Handles what those trainers have in common: one network per seat (or one
shared by every seat), the :class:`MultiSeatCollector`, the league, action-space
checks, and the checkpoint layout the rest of the library reads
(``models_state_dict`` + ``seat_model_cfgs`` for per-seat runs, so
``ckpt:PATH#seatN`` works for every algorithm).
"""

from __future__ import annotations

import copy
import os
from typing import Any, Optional, Sequence

import numpy as np
import torch

from icecream import (
    ACTION_LAYOUT_VERSION,
    INFOSET_SCHEMA_VERSION,
    ActionLayout,
    RuleConfig,
    __version__ as icecream_ver,
)
from icecream_rl.algos.base import CheckpointManifest, Trainer, check_flat_obs_version
from icecream_rl.models.base import PolicyNet
from icecream_rl.rollout.multiseat import MultiSeatCollector


def action_space_mismatch(model: Any, rules: RuleConfig) -> Optional[str]:
    """Why ``model`` cannot act under ``rules``, or ``None`` when it can.

    Fixed-width models must match the ruleset's action count exactly. Models
    with a ``dynamic_action_space`` size their logits from each observation, so
    their ``layout`` only has to be large enough to hold the table.
    """
    layout = getattr(model, "layout", None)
    if layout is None:
        return None
    if getattr(model, "dynamic_action_space", False):
        if layout.num_players >= rules.num_players and layout.max_slots >= rules.max_slots:
            return None
        return (
            f"model capacity is max_players={layout.num_players}, "
            f"max_slots={layout.max_slots} but the ruleset needs at least "
            f"num_players={rules.num_players}, max_slots={rules.max_slots}. "
            "Raise max_players/max_slots in the model config."
        )
    expected = ActionLayout(rules.num_players, rules.max_slots).total_actions
    if layout.total_actions == expected:
        return None
    return (
        f"model action space has {layout.total_actions} actions "
        f"(num_players={layout.num_players}, max_slots={layout.max_slots}) but the "
        f"ruleset needs {expected} (num_players={rules.num_players}, "
        f"max_slots={rules.max_slots}). Set num_players and max_slots in the "
        "model config to match the rules."
    )


def check_action_space(models: Sequence[PolicyNet], rules: RuleConfig, label: str) -> None:
    """Refuse to train a model whose policy head is the wrong width for the rules."""
    for k, m in enumerate(models):
        err = action_space_mismatch(m, rules)
        if err is not None:
            raise ValueError(f"{label} {k}: {err}")


def as_model_list(model: Any, n: int) -> list[PolicyNet]:
    """Normalize a model argument (one model, a list or a dict) into ``n`` models.

    Missing entries are filled with deep copies of the first model.
    """
    if isinstance(model, dict):
        model = list(model.values())
    if isinstance(model, (list, tuple)):
        models = list(model)
    else:
        models = [model]
    while len(models) < n:
        models.append(copy.deepcopy(models[0]))
    return models[:n]


class SeatTrainerBase(Trainer):
    """Base class: ``num_learners`` policies driving a :class:`MultiSeatCollector`."""

    algo_name = "seat"
    eval_temperature = 0.0

    def __init__(
        self,
        model: Any,
        rules: Optional[RuleConfig],
        shared_policy: bool,
        num_envs: int,
        rollout_steps: int,
        device: str,
        model_cfg: Optional[dict[str, Any]],
        seat_model_cfgs: Optional[Sequence[dict[str, Any]]],
        max_total_steps: int,
        seed: Optional[int] = None,
    ) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.num_players = self.rules.num_players
        self.shared_policy = shared_policy
        self.num_learners = 1 if shared_policy else self.num_players
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.device = torch.device(device)
        self.model_cfg = dict(model_cfg or {})
        self.seat_model_cfgs = list(seat_model_cfgs) if seat_model_cfgs else None
        self.max_total_steps = max_total_steps
        self.total_steps = 0

        self.models: list[PolicyNet] = as_model_list(model, self.num_learners)
        for m in self.models:
            m.to(self.device)
            if m.obs_view != "flat":
                raise ValueError(
                    f"{type(self).__name__} needs a flat-observation model "
                    f"(flat_mlp, gru_flat, lstm_flat, dmc_mlp, ...); "
                    f"{type(m).__name__} uses '{m.obs_view}'."
                )
        self.model = self.models[0]
        check_action_space(self.models, self.rules, "policy")

        self.collector = MultiSeatCollector(
            self.rules, num_envs, obs_view="flat", seed=seed,
            on_episode_start=self.on_episode_start,
        )
        sample = self.collector.obs_fn(self.collector.env.infosets()[:1])
        self.obs_dim = int(np.asarray(sample).shape[-1])

    # ----------------------------------------------------------------- hooks

    def learner_of(self, seat: int) -> int:
        return 0 if self.shared_policy else seat

    def on_episode_start(self, env: int, learner_seats: list[int]) -> None:
        """Called when a game starts in ``env``; override for per-episode state."""

    def set_league(self, league: Any) -> None:
        self.collector.set_league(league)

    # ----------------------------------------------------- learner interface
    #
    # One train step is ``begin_collect()``, then the collector drives
    # ``policy_fn`` (choose actions) and ``emit`` (receive this learner's
    # finished transitions), then ``end_collect()`` does any learning still due
    # and returns the step's metrics. The population league calls the same
    # methods from its own collector, which is how a trainer learns at a table
    # it shares with other learners.

    def begin_collect(self) -> None:
        """Start a collection period (reset per-update accumulators)."""

    def policy_fn(self, seat: int, idxs: list[int], obs: Any, masks: np.ndarray, infos: list):
        """Actions for the games ``idxs``, all waiting on ``seat``: ``(actions, metas)``."""
        raise NotImplementedError

    def emit(self, t: Any) -> None:
        """Receive one finished transition of this learner."""
        raise NotImplementedError

    def end_collect(self) -> dict[str, float]:
        """Finish the period: learn from what was collected, return metrics."""
        return {"steps": float(self.total_steps)}

    def bind_envs(self, num_envs: int, game_of: Any = None) -> None:
        """Size per-game state for a collector running ``num_envs`` games."""

    def train_step(self) -> dict[str, float]:
        self.begin_collect()
        before = self.collector.total_steps
        self.collector.collect(self.rollout_steps, self.policy_fn, self.emit)
        self.total_steps += self.collector.total_steps - before
        return self.end_collect()

    @property
    def recent_actions(self) -> list[list[int]]:
        return self.collector.recent_actions

    def seat_reward_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for p in range(self.num_players):
            r = self.collector.mean_recent_reward(p)
            if r is not None:
                out[f"p{p}_reward"] = r
        return out

    def _to_tensor(self, x: np.ndarray, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    def forward_logits(self, model: PolicyNet, obs: np.ndarray, masks: np.ndarray) -> torch.Tensor:
        """Masked logits/Q-values for a batch of flat observations (no recurrence)."""
        out = model(
            self._to_tensor(obs), state=None,
            mask=self._to_tensor(masks, dtype=torch.bool), privileged=None,
        )
        return out.logits

    # ---------------------------------------------------------- checkpoints

    def _manifest(self, hparams: dict[str, Any]) -> CheckpointManifest:
        return CheckpointManifest(
            model_name=self.model.__class__.__name__,
            config=self.model_cfg,
            obs_view=self.model.obs_view,
            icecream_version=icecream_ver,
            action_layout_version=ACTION_LAYOUT_VERSION,
            infoset_schema_version=INFOSET_SCHEMA_VERSION,
            rules_hash=self.rules.rule_hash(),
            total_steps=self.total_steps,
            algo_name=self.algo_name,
            hparams={"shared_policy": self.shared_policy, **hparams},
        )

    def _save(self, path: str, hparams: dict[str, Any], extra: dict[str, Any]) -> CheckpointManifest:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        manifest = self._manifest(hparams)
        data: dict[str, Any] = {
            "manifest": manifest.to_dict(),
            "model_state_dict": self.models[0].state_dict(),
        }
        if not self.shared_policy:
            data["models_state_dict"] = [m.state_dict() for m in self.models]
            if self.seat_model_cfgs is not None:
                data["seat_model_cfgs"] = self.seat_model_cfgs
        data.update(extra)
        torch.save(data, path)
        return manifest

    def _load(self, path: str) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device)
        manifest = ckpt["manifest"]
        check_flat_obs_version(manifest)
        if manifest["action_layout_version"] != ACTION_LAYOUT_VERSION:
            raise ValueError("Mismatched ACTION_LAYOUT_VERSION in checkpoint")
        if manifest["infoset_schema_version"] != INFOSET_SCHEMA_VERSION:
            raise ValueError("Mismatched INFOSET_SCHEMA_VERSION in checkpoint")
        if manifest.get("rules_hash") not in (None, self.rules.rule_hash()):
            raise ValueError(
                f"Checkpoint rules_hash {manifest['rules_hash']} does not match the "
                f"current ruleset {self.rules.rule_hash()}"
            )
        if manifest.get("algo_name") != self.algo_name:
            raise ValueError(
                f"Checkpoint was written by '{manifest.get('algo_name')}', "
                f"not '{self.algo_name}'"
            )
        per_seat = ckpt.get("models_state_dict")
        states = per_seat if per_seat is not None else [ckpt["model_state_dict"]]
        if len(states) != len(self.models):
            raise ValueError(
                f"Checkpoint holds {len(states)} policies but this trainer has "
                f"{len(self.models)}; shared_policy and num_players must match."
            )
        for m, sd in zip(self.models, states):
            m.load_state_dict(sd)
        self.total_steps = int(manifest.get("total_steps", 0))
        return ckpt
