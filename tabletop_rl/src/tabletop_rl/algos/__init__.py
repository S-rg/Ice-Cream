"""RL algorithms package."""

from icecream_rl.algos.a2c import A2CTrainer
from icecream_rl.algos.base import CheckpointManifest, Trainer
from icecream_rl.algos.boltzmann_dqn import BoltzmannDQNTrainer
from icecream_rl.algos.cfr import CFRTrainer
from icecream_rl.algos.deep_cfr import DeepCFRTrainer
from icecream_rl.algos.dmc import DMCTrainer
from icecream_rl.algos.escher import ESCHERTrainer
from icecream_rl.algos.mccfr import ExternalSamplingMCCFRTrainer, OutcomeSamplingMCCFRTrainer
from icecream_rl.algos.dqn import DQNTrainer
from icecream_rl.algos.imitation import ImitationTrainer
from icecream_rl.algos.nfsp import NFSPTrainer
from icecream_rl.algos.tabular_q import TabularQTrainer
from icecream_rl.algos.mappo import MAPPOTrainer, get_model_summary, log_model_profile
from icecream_rl.algos.policy_gradient import (
    NeuRDTrainer,
    PolicyGradientTrainer,
    QPGTrainer,
    RMPGTrainer,
    RPGTrainer,
)
from icecream_rl.algos.ppo import PPOTrainer
from icecream_rl.algos.spiel_cfr import CFRPlusTrainer, DiscountedCFRTrainer, FullWidthCFRTrainer
from icecream_rl.algos.registry import TRAINER_REGISTRY, build_trainer, register_trainer

__all__ = [
    "Trainer",
    "CheckpointManifest",
    "PPOTrainer",
    "MAPPOTrainer",
    "A2CTrainer",
    "DQNTrainer",
    "NFSPTrainer",
    "DMCTrainer",
    "CFRTrainer",
    "TabularQTrainer",
    "ImitationTrainer",
    "BoltzmannDQNTrainer",
    "PolicyGradientTrainer",
    "QPGTrainer",
    "RPGTrainer",
    "RMPGTrainer",
    "NeuRDTrainer",
    "OutcomeSamplingMCCFRTrainer",
    "ExternalSamplingMCCFRTrainer",
    "DeepCFRTrainer",
    "ESCHERTrainer",
    "FullWidthCFRTrainer",
    "CFRPlusTrainer",
    "DiscountedCFRTrainer",
    "TRAINER_REGISTRY",
    "build_trainer",
    "register_trainer",
    "get_model_summary",
    "log_model_profile",
]
