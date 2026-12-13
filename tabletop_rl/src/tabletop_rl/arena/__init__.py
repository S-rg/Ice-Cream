"""Arena evaluation package."""

from icecream_rl.arena.arena import Arena, MatchResult
from icecream_rl.arena.benchmarks import (
    BENCHMARK_SUITES,
    get_benchmark_rules,
    get_benchmark_suite,
    list_benchmark_suites,
)
from icecream_rl.arena.multiplayer import (
    MultiplayerArena,
    MultiplayerResult,
    MultiplayerTournamentResult,
    format_multiplayer_standings,
    format_multiplayer_table,
    multiplayer_round_robin,
)
from icecream_rl.arena.ratings import LeaderboardEntry, Ratings
from icecream_rl.arena.report import format_leaderboard_table, format_payoff_matrix
from icecream_rl.arena.tournament import Tournament, TournamentResult

__all__ = [
    "Arena",
    "MatchResult",
    "MultiplayerArena",
    "MultiplayerResult",
    "format_multiplayer_table",
    "MultiplayerTournamentResult",
    "multiplayer_round_robin",
    "format_multiplayer_standings",
    "BENCHMARK_SUITES",
    "get_benchmark_rules",
    "list_benchmark_suites",
    "Tournament",
    "TournamentResult",
    "Ratings",
    "LeaderboardEntry",
    "get_benchmark_suite",
    "format_leaderboard_table",
    "format_payoff_matrix",
]
