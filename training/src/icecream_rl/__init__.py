"""Ice Cream RL: Reinforcement learning, neural models, and leagues."""

__version__ = "0.1.0"

from icecream_rl.agents.base import Agent, AgentCaps, BatchedAgent, DecisionContext
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.agents.registry import build_agent, register_agent
from icecream_rl.algos.base import CheckpointManifest, Trainer
from icecream_rl.algos.ppo import PPOTrainer
from icecream_rl.arena.arena import Arena, MatchResult
from icecream_rl.arena.ratings import LeaderboardEntry, Ratings
from icecream_rl.arena.tournament import Tournament, TournamentResult
from icecream_rl.models.base import PolicyNet, PolicyOutput
from icecream_rl.models.registry import build_model, register_model
from icecream_rl.models.zoo.flat_models import FlatMLPPolicyNet, GRUFlatPolicyNet
from icecream_rl.models.zoo.slot_transformer_gru import SlotTransformerGRU
from icecream_rl.obs.registry import get_obs_view, register_obs_view
from icecream_rl.rollout.vec_env import VecEnv

__all__ = [
    "__version__",
    "Agent",
    "BatchedAgent",
    "AgentCaps",
    "DecisionContext",
    "register_agent",
    "build_agent",
    "NeuralAgent",
    "PolicyNet",
    "PolicyOutput",
    "register_model",
    "build_model",
    "SlotTransformerGRU",
    "FlatMLPPolicyNet",
    "GRUFlatPolicyNet",
    "Trainer",
    "PPOTrainer",
    "CheckpointManifest",
    "Arena",
    "MatchResult",
    "Tournament",
    "TournamentResult",
    "Ratings",
    "LeaderboardEntry",
    "register_obs_view",
    "get_obs_view",
    "VecEnv",
]
