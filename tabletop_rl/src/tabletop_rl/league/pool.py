"""League Pool maintaining active and historical agent checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
from icecream_rl.agents.base import Agent
from icecream_rl.agents.rule_based import HeuristicRLAgent, RandomRLAgent


@dataclass
class PoolEntry:
    agent_id: str
    agent: Agent
    games_played: int = 0
    wins: int = 0
    elo: float = 1200.0


class LeaguePool:
    """Historical agent pool for league training and self-play."""

    def __init__(self) -> None:
        self.entries: dict[str, PoolEntry] = {}
        # Add baseline anchors
        self.add_agent("random", RandomRLAgent(), elo=1000.0)
        self.add_agent("heuristic", HeuristicRLAgent(), elo=1300.0)

    def add_agent(self, agent_id: str, agent: Agent, elo: float = 1200.0) -> None:
        self.entries[agent_id] = PoolEntry(agent_id=agent_id, agent=agent, elo=elo)

    def get_agent(self, agent_id: str) -> Agent:
        return self.entries[agent_id].agent

    def all_agents(self) -> list[Agent]:
        return [e.agent for e in self.entries.values()]
