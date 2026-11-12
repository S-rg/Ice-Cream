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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
