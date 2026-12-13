"""The network interface every algorithm calls, and the model spec it is built for."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn

from tabletop_rl.core.game import GameSpec
from tabletop_rl.core.spaces import Space, flat_dim, space_from_dict

NEG_INF = -1e9


@dataclass
class ModelSpec:
    """What a network needs to know about the game it plays."""

    obs_space: Space
    num_actions: int
    num_players: int
    privileged_space: Optional[Space] = None

    @classmethod
    def from_game(cls, spec: GameSpec) -> "ModelSpec":
        return cls(spec.obs_space, spec.num_actions, spec.num_players, spec.privileged_space)

    @property
    def privileged_dim(self) -> int:
        return flat_dim(self.privileged_space) if self.privileged_space is not None else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_space": self.obs_space.describe(),
            "num_actions": self.num_actions,
            "num_players": self.num_players,
            "privileged_space": self.privileged_space.describe() if self.privileged_space else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelSpec":
        priv = d.get("privileged_space")
        return cls(
            space_from_dict(d["obs_space"]),
            int(d["num_actions"]),
            int(d["num_players"]),
            space_from_dict(priv) if priv else None,
        )


@dataclass
class PolicyOutput:
    """What a network returns for a batch of decisions.

    ``logits`` are masked (illegal actions at -1e9); ``raw_logits`` are not, and
    value-based methods read them as Q-values when the network has no ``q`` head.
    ``values`` is one value per player in *relative* order: index 0 is the
    observer, index k is player ``(observer + k) % num_players``. ``value`` is the
    observer's own value (``values[:, 0]`` for vector heads).
    """

    logits: torch.Tensor
    value: Optional[torch.Tensor] = None
    values: Optional[torch.Tensor] = None
    q: Optional[torch.Tensor] = None
    raw_logits: Optional[torch.Tensor] = None
    aux: dict[str, torch.Tensor] = field(default_factory=dict)
    state: Optional[torch.Tensor] = None


class PolicyNet(nn.Module, ABC):
    """Base class of every network. Subclass it to bring your own architecture."""

    spec: ModelSpec
    model_cfg: dict[str, Any]

    @abstractmethod
    def initial_state(self, batch_size: int, device: torch.device | str = "cpu") -> Optional[torch.Tensor]:
        """Initial recurrent state ``[B, state_dim]``, or None for feed-forward networks."""

    @abstractmethod
    def forward(
        self,
        obs: Any,
        state: Optional[torch.Tensor],
        mask: torch.Tensor,
        privileged: Optional[torch.Tensor] = None,
    ) -> PolicyOutput:
        ...

    @property
    def recurrent(self) -> bool:
        return self.initial_state(1) is not None

    def aux_losses(self, out: PolicyOutput, targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {}
