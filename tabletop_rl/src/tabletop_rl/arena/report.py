"""Report generation for tournament leaderboards and payoff matrices."""

from __future__ import annotations

from icecream_rl.arena.ratings import LeaderboardEntry
from icecream_rl.arena.tournament import TournamentResult


def format_leaderboard_table(leaderboard: list[LeaderboardEntry]) -> str:
    """Format ranked leaderboard as a GitHub-flavored Markdown table."""
    lines = [
        "| Rank | Agent | Elo Rating | Win Rate |",
        "|:---:|:---|:---:|:---:|",
    ]
    for e in leaderboard:
        lines.append(f"| {e.rank} | **{e.name}** | {e.elo:.1f} | {e.win_rate * 100:.1f}% |")
    return "\n".join(lines)


def format_payoff_matrix(result: TournamentResult) -> str:
    """Format payoff matrix as a Markdown table."""
    names = result.agent_names
    header = "| Agent | " + " | ".join(names) + " |"
    sep = "|:---| " + " | ".join([":---:" for _ in names]) + " |"
    lines = [header, sep]

    for i, name_row in enumerate(names):
        row_vals = [f"{result.payoff_matrix[i, j] * 100:.1f}%" for j in range(len(names))]
        lines.append(f"| **{name_row}** | " + " | ".join(row_vals) + " |")

    return "\n".join(lines)
