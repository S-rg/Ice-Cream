"""Agents: the common interface for everything that plays, and the built-in agents."""

from tabletop_rl.agents.base import Agent, AgentCaps, BatchedAgent, DecisionContext
from tabletop_rl.agents.registry import AGENT_REGISTRY, build_agent, register_agent
from tabletop_rl.agents.simple import (
    FirstLegalAgent,
    LLMAgent,
    NeuralAgent,
    RandomAgent,
    RemoteAgent,
    TablePolicyAgent,
)
from tabletop_rl.agents.minimax import MinimaxAgent
from tabletop_rl.agents.search import MCTSAgent

__all__ = ["Agent", "AgentCaps", "BatchedAgent", "DecisionContext", "AGENT_REGISTRY", "build_agent",
           "register_agent", "RandomAgent", "MinimaxAgent", "FirstLegalAgent", "NeuralAgent", "TablePolicyAgent", "LLMAgent",
           "RemoteAgent", "MCTSAgent"]
