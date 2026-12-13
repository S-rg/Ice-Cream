"""Training algorithms, registered by name (see :func:`tabletop_rl.algos.registry.build_trainer`).

Importing this package registers every built-in trainer.
"""

from tabletop_rl.algos import (  # noqa: F401
    alphazero,
    boltzmann_dqn,
    cfr,
    deep_cfr,
    dmc,
    dqn,
    escher,
    imitation,
    mccfr,
    nfsp,
    onpolicy,
    policy_gradient,
    spiel_cfr,
    tabular_q,
)
from tabletop_rl.algos.base import CheckpointManifest, GameLearner, Trainer, agent_from_policy, register_policy_kind
from tabletop_rl.algos.registry import TRAINER_REGISTRY, build_trainer, register_trainer, trainer_class

__all__ = ["Trainer", "GameLearner", "CheckpointManifest", "agent_from_policy", "register_policy_kind",
           "TRAINER_REGISTRY", "build_trainer", "register_trainer", "trainer_class"]
