"""Agents package exporting Agent base classes, registry, and concrete implementations."""

from icecream_rl.agents.base import Agent, AgentCaps, BatchedAgent, DecisionContext
from icecream_rl.agents.llm import LLMAgent
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.agents.registry import AGENT_REGISTRY, build_agent, register_agent
from icecream_rl.agents.remote import RemoteAgent
from icecream_rl.agents.rule_based import (
    CardCountingAgent,
    HeuristicRLAgent,
    RandomRLAgent,
)
from icecream_rl.agents.search import DeterminizedMCAgent
from icecream_rl.agents.tabular import TabularQAgent

__all__ = [
    "Agent",
    "BatchedAgent",
    "AgentCaps",
    "DecisionContext",
    "register_agent",
    "build_agent",
    "AGENT_REGISTRY",
    "RandomRLAgent",
    "HeuristicRLAgent",
    "CardCountingAgent",
    "DeterminizedMCAgent",
    "TabularQAgent",
    "NeuralAgent",
    "LLMAgent",
    "RemoteAgent",
]
