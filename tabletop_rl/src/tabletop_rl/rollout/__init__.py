"""Rollout package for parallel collection, transitions, and reward shaping."""

from icecream_rl.rollout.collector import TrajectoryBuffer, Transition
from icecream_rl.rollout.opponent_sampler import OpponentSampler
from icecream_rl.rollout.rewards import (
    compute_final_reward,
    compute_potential,
    compute_shaped_reward,
)
from icecream_rl.rollout.vec_env import VecEnv

__all__ = [
    "TrajectoryBuffer",
    "Transition",
    "OpponentSampler",
    "compute_final_reward",
    "compute_potential",
    "compute_shaped_reward",
    "VecEnv",
]
