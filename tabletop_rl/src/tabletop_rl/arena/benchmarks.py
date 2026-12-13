"""Standard benchmark rulesets for evaluation."""

from __future__ import annotations

from typing import Any

from icecream import RuleConfig
from icecream_rl.arena.arena import Arena

# Each suite is a named ruleset. Two-player suites are played with the
# duplicate-deal Arena; larger ones with the seat-rotated MultiplayerArena.
BENCHMARK_SUITES: dict[str, dict[str, Any]] = {
    # Full rules, 2 players.
    "core2p": dict(num_players=2, max_slots=4),
    # Powers and matching off, 2 players.
    "ablation_rules": dict(
        num_players=2, max_slots=4, powers_enabled=False, matching_enabled=False
    ),
    # Full rules, 3 players.
    "nplayer": dict(num_players=3, max_slots=4),
    # Full rules, 4 players (matches configs/mappo_4p_hetero.yaml).
    "core4p": dict(num_players=4, max_slots=4),
    # Penalty on, 6 slots, 2 players.
    "robustness": dict(
        num_players=2, max_slots=6, penalty_enabled=True, matching_enabled=True
    ),
}


def list_benchmark_suites() -> list[str]:
    return list(BENCHMARK_SUITES)


def get_benchmark_rules(suite_name: str) -> RuleConfig:
    """Return the ruleset for a named benchmark suite."""
    if suite_name not in BENCHMARK_SUITES:
        raise ValueError(
            f"Unknown benchmark suite: '{suite_name}'. "
            f"Available: {list_benchmark_suites()}"
        )
    return RuleConfig(**BENCHMARK_SUITES[suite_name])


def get_benchmark_suite(suite_name: str, n_games: int = 50) -> Arena:
    """Return a configured two-player Arena for a benchmark suite.

    Suites with more than two players cannot be played by ``Arena``; use
    :func:`get_benchmark_rules` with ``MultiplayerArena`` for those.
    """
    rules = get_benchmark_rules(suite_name)
    if rules.num_players != 2:
        raise ValueError(
            f"Suite '{suite_name}' is a {rules.num_players}-player suite; "
            "use get_benchmark_rules() with MultiplayerArena instead of Arena."
        )
    return Arena(rules=rules, n_games=n_games, duplicate_deals=True)
