"""Tournament runner and payoff matrix computation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from icecream_rl.agents.base import Agent
from icecream_rl.arena.arena import Arena, MatchResult


@dataclass
class TournamentResult:
    agent_names: list[str]
    payoff_matrix: np.ndarray  # [M, M] win rate of row i against col j
    match_results: dict[tuple[int, int], MatchResult]


class Tournament:
    """Runs round-robin tournaments across pools of agents."""

    def __init__(self, agents: dict[str, Agent]) -> None:
        self.agents = agents
        self.names = list(agents.keys())

    def round_robin(self, arena: Arena) -> TournamentResult:
        m = len(self.names)
        payoff = np.zeros((m, m), dtype=np.float32)
        matches: dict[tuple[int, int], MatchResult] = {}

        for i in range(m):
            payoff[i, i] = 0.5  # Self vs self
            for j in range(i + 1, m):
                name_a, name_b = self.names[i], self.names[j]
                res = arena.play(
                    self.agents[name_a], self.agents[name_b], name_a, name_b
                )
                matches[(i, j)] = res
                payoff[i, j] = res.a_winrate
                payoff[j, i] = 1.0 - res.a_winrate

        return TournamentResult(
            agent_names=self.names,
            payoff_matrix=payoff,
            match_results=matches,
        )
