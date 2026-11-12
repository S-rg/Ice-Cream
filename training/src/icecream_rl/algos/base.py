"""Base Trainer class and CheckpointManifest specification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Optional
import torch

from icecream import (
    ACTION_LAYOUT_VERSION,
    INFOSET_SCHEMA_VERSION,
    RuleConfig,
    __version__ as icecream_ver,
)
from icecream_rl.models.base import PolicyNet
from icecream_rl.obs.flat import FLAT_OBS_VERSION
from icecream_rl.obs.privileged import PRIV_OBS_VERSION


@dataclass
class CheckpointManifest:
    model_name: str
    config: dict[str, Any]
    obs_view: str
    icecream_version: str
    action_layout_version: int
    infoset_schema_version: int
    rules_hash: str
    total_steps: int
    algo_name: str = "ppo"
    hparams: dict[str, Any] = field(default_factory=dict)
    flat_obs_version: int = FLAT_OBS_VERSION
    priv_obs_version: int = PRIV_OBS_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Views whose encoders do not include the flat observation.
_NON_FLAT_VIEWS = ("tokens", "text")


def check_flat_obs_version(manifest: dict[str, Any]) -> None:
    """Reject a checkpoint trained on a different flat-observation layout.

    Manifests written before the field existed used layout 1. Token and text
    models never see the flat vector, so they skip that check. Every neural
    critic reads the privileged vector, so its layout is checked for all.
    """
    priv = int(manifest.get("priv_obs_version", 1))
    if priv != PRIV_OBS_VERSION:
        raise ValueError(
            f"Checkpoint uses privileged critic layout v{priv}, but this code uses "
            f"v{PRIV_OBS_VERSION}; retrain it (the critic input size changed)"
        )
    if manifest.get("obs_view") in _NON_FLAT_VIEWS:
        return
    found = int(manifest.get("flat_obs_version", 1))
    if found != FLAT_OBS_VERSION:
        raise ValueError(
            f"Checkpoint uses flat observation layout v{found}, but this code uses "
            f"v{FLAT_OBS_VERSION}; retrain it (the observation size changed)"
        )


class Trainer(ABC):
    """Abstract base trainer governing policy optimization independently of model choice."""

    @abstractmethod
    def train_step(self) -> dict[str, float]:
        """Perform one data collection and parameter update cycle."""
        ...

    @abstractmethod
    def save_checkpoint(self, path: str) -> CheckpointManifest:
        """Save network weights and manifest to disk."""
        ...

    @abstractmethod
    def load_checkpoint(self, path: str) -> None:
        """Load network weights and verify compatibility."""
        ...
