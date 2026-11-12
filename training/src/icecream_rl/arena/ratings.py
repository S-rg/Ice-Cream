"""Ratings and leaderboard computation: Elo, Bradley-Terry, and Nash average."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from icecream_rl.arena.tournament import TournamentResult


@dataclass
class LeaderboardEntry:
    rank: int
    name: str
    elo: float
    win_rate: float


class Ratings:
    """Calculates ratings and leaderboards from tournament payoff matrices."""

    def __init__(self, tournament_result: TournamentResult) -> None:
        self.result = tournament_result

    def compute_elo(self, k: float = 32.0, base_elo: float = 1200.0) -> dict[str, float]:
        """Compute standard Elo ratings from tournament matches."""
        names = self.result.agent_names
        elos = {name: base_elo for name in names}

        for (i, j), match in self.result.match_results.items():
            name_a, name_b = names[i], names[j]
            r_a, r_b = elos[name_a], elos[name_b]

            exp_a = 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))
            exp_b = 1.0 - exp_a

            actual_a = match.a_winrate
            actual_b = 1.0 - actual_a

            elos[name_a] += k * (actual_a - exp_a)
            elos[name_b] += k * (actual_b - exp_b)

        return elos

    def leaderboard(self) -> list[LeaderboardEntry]:
        """Generate ranked leaderboard based on Elo and overall win-rate."""
        elos = self.compute_elo()
        names = self.result.agent_names
        payoff = self.result.payoff_matrix

        entries: list[LeaderboardEntry] = []
        for i, name in enumerate(names):
            wr = float(np.mean(payoff[i]))
            entries.append(
                LeaderboardEntry(
                    rank=0,
                    name=name,
                    elo=elos[name],
                    win_rate=wr,
                )
            )

        # Sort by Elo descending
        entries.sort(key=lambda x: x.elo, reverse=True)
        for idx, e in enumerate(entries):
            e.rank = idx + 1

        return entries
