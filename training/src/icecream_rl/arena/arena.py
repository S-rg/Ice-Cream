"""Arena: fair head-to-head evaluation with duplicate deals and seat swapping."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence
import numpy as np

from icecream import GameResult, RuleConfig, play_game
from icecream_rl.agents.base import Agent


class AgentPlayerAdapter:
    """Adapts an Agent to icecream.Player protocol for referee evaluation."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    def reset(self, seat: int, rules: RuleConfig, seed: int) -> None:
        self.agent.reset(seat, rules, seed)

    def act(self, infoset, mask: np.ndarray) -> int:
        return self.agent.act_player(infoset, mask)

    def observe(self, event) -> None:
        self.agent.observe(event)


@dataclass
class MatchResult:
    agent_a_name: str
    agent_b_name: str
    n_games: int
    a_wins: int
    b_wins: int
    draws: int
    a_mean_score: float
    b_mean_score: float
    # Wins and draws count deals: with duplicate deals one deal is two games
    # (seats swapped) decided by the pair's total, so
    # a_wins + b_wins + draws == n_deals, and n_games == 2 * n_deals.
    n_deals: int = 0

    @property
    def a_winrate(self) -> float:
        """A's score share, a draw counting half to each side."""
        total = self.a_wins + self.b_wins + self.draws
        return (self.a_wins + 0.5 * self.draws) / total if total > 0 else 0.5


class Arena:
    """Evaluates agent matchups with duplicate deals to eliminate deal luck."""

    def __init__(
        self,
        rules: RuleConfig | None = None,
        n_games: int = 100,
        duplicate_deals: bool = True,
        seed: int = 42,
    ) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.n_games = n_games
        self.duplicate_deals = duplicate_deals
        self.rng = np.random.default_rng(seed)

    def play(
        self,
        agent_a: Agent,
        agent_b: Agent,
        name_a: str = "Agent_A",
        name_b: str = "Agent_B",
    ) -> MatchResult:
        a_wins = 0
        b_wins = 0
        draws = 0
        a_scores: list[float] = []
        b_scores: list[float] = []

        seeds = self.rng.integers(0, 2**31 - 1, size=self.n_games)

        # Self-play: a shared instance would have its seat and recurrent state
        # overwritten by the other seat. Shallow-copy so weights stay shared.
        if agent_b is agent_a:
            agent_b = copy.copy(agent_b)

        p_a = AgentPlayerAdapter(agent_a)
        p_b = AgentPlayerAdapter(agent_b)

        for s in seeds:
            # Game 1: A is seat 0, B is seat 1
            res1: GameResult = play_game([p_a, p_b], rules=self.rules, seed=int(s))
            score_a1, score_b1 = res1.scores[0], res1.scores[1]
            a_scores.append(score_a1)
            b_scores.append(score_b1)

            if self.duplicate_deals:
                # Duplicate deal: exact same seed, swap seats (B is seat 0, A is seat 1)
                res2: GameResult = play_game([p_b, p_a], rules=self.rules, seed=int(s))
                score_b2, score_a2 = res2.scores[0], res2.scores[1]
                a_scores.append(score_a2)
                b_scores.append(score_b2)

                # Pair aggregate score (lower score wins)
                tot_a = score_a1 + score_a2
                tot_b = score_b1 + score_b2
                if tot_a < tot_b:
                    a_wins += 1
                elif tot_b < tot_a:
                    b_wins += 1
                else:
                    draws += 1
            else:
                if score_a1 < score_b1:
                    a_wins += 1
                elif score_b1 < score_a1:
                    b_wins += 1
                else:
                    draws += 1

        return MatchResult(
            agent_a_name=name_a,
            agent_b_name=name_b,
            n_games=len(seeds) * (2 if self.duplicate_deals else 1),
            a_wins=a_wins,
            b_wins=b_wins,
            draws=draws,
            a_mean_score=float(np.mean(a_scores)),
            b_mean_score=float(np.mean(b_scores)),
            n_deals=len(seeds),
        )
