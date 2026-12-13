"""Training algorithms. Importing this package registers every built-in trainer."""

from tabletop_rl.algos.base import CheckpointManifest, GameLearner, Trainer
from tabletop_rl.algos.registry import TRAINER_REGISTRY, build_trainer, register_trainer, trainer_class
from tabletop_rl.algos import alphazero, onpolicy  # noqa: F401

__all__ = ["Trainer", "GameLearner", "CheckpointManifest", "TRAINER_REGISTRY", "build_trainer", "register_trainer",
           "trainer_class"]
