"""Seat-balanced evaluation for games with more than two players.

``arena.Arena`` pairs exactly two agents and controls for deal luck by replaying
each deal with the seats swapped. This module generalizes that idea to P players:
each deal is replayed P times, cycling the agent-to-seat assignment, so every
agent occupies every seat on every deal. Scores are therefore comparable across
agents without seat position confounding the result, which matters here because
turn order and the relative-opponent indexing of powers are not symmetric.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from typing import Sequence
import numpy as np

from icecream import GameResult, RuleConfig, play_game
from icecream_rl.agents.base import Agent
from icecream_rl.arena.arena import AgentPlayerAdapter


@dataclass
class MultiplayerResult:
    """Aggregate outcome of a seat-balanced multiplayer evaluation."""

    names: list[str]
    n_games: int
    n_deals: int
    wins: dict[str, int] = field(default_factory=dict)
    shared_wins: dict[str, float] = field(default_factory=dict)
    mean_score: dict[str, float] = field(default_factory=dict)
    seat_mean_score: dict[str, list[float]] = field(default_factory=dict)
    draws: int = 0

    def winrate(self, name: str) -> float:
        """Share of games won outright, ties counted fractionally."""
        if self.n_games == 0:
            return 0.0
        return (self.wins[name] + self.shared_wins[name]) / float(self.n_games)

    def ranking(self) -> list[tuple[str, float, float]]:
        """Agents ordered best-first as (name, winrate, mean_score)."""
        rows = [(n, self.winrate(n), self.mean_score[n]) for n in self.names]
        # Lower score is better in Ice Cream, so break winrate ties on score.
        return sorted(rows, key=lambda r: (-r[1], r[2]))


class MultiplayerArena:
    """Evaluates P agents against each other with every seat rotation."""

    def __init__(
        self,
        rules: RuleConfig | None = None,
        n_deals: int = 50,
        seed: int = 12345,
        rotate_seats: bool = True,
    ) -> None:
        self.rules = rules if rules is not None else RuleConfig()
        self.n_deals = n_deals
        self.rotate_seats = rotate_seats
        self.seed = seed

    def play(
        self,
        agents: Sequence[Agent],
        names: Sequence[str] | None = None,
    ) -> MultiplayerResult:
        p = self.rules.num_players
        if len(agents) != p:
            raise ValueError(
                f"Expected {p} agents for a {p}-player ruleset, got {len(agents)}"
            )

        agent_names = (
            list(names) if names is not None else [f"agent_{i}" for i in range(p)]
        )
        if len(set(agent_names)) != len(agent_names):
            raise ValueError(f"Agent names must be unique, got {agent_names}")

        # A stateful agent cannot hold two seats in one game, since both seats
        # would share one recurrent state. Shallow-copy repeats so each seat has
        # its own state while still sharing the underlying weights.
        seats_agents: list[Agent] = []
        seen: list[int] = []
        for a in agents:
            if id(a) in seen:
                a = copy.copy(a)
            seen.append(id(a))
            seats_agents.append(a)

        wins = {n: 0 for n in agent_names}
        shared = {n: 0.0 for n in agent_names}
        scores: dict[str, list[float]] = {n: [] for n in agent_names}
        seat_scores: dict[str, list[list[float]]] = {
            n: [[] for _ in range(p)] for n in agent_names
        }
        draws = 0

        rng = np.random.default_rng(self.seed)
        deal_seeds = rng.integers(0, 2**31 - 1, size=self.n_deals)
        rotations = range(p) if self.rotate_seats else range(1)

        for s in deal_seeds:
            for rot in rotations:
                # Agent i sits in seat (i + rot) % p.
                seat_of = [(i + rot) % p for i in range(p)]
                table: list[Agent | None] = [None] * p
                for i, seat in enumerate(seat_of):
                    table[seat] = seats_agents[i]

                players = [AgentPlayerAdapter(a) for a in table]  # type: ignore[arg-type]
                res: GameResult = play_game(
                    players, rules=self.rules, seed=int(s)
                )

                game_scores = [float(res.scores[seat_of[i]]) for i in range(p)]
                for i, name in enumerate(agent_names):
                    scores[name].append(game_scores[i])
                    seat_scores[name][seat_of[i]].append(game_scores[i])

                # Lower score wins; split credit on a tie.
                best = min(game_scores)
                winners = [i for i, sc in enumerate(game_scores) if sc == best]
                if len(winners) == 1:
                    wins[agent_names[winners[0]]] += 1
                else:
                    draws += 1
                    for i in winners:
                        shared[agent_names[i]] += 1.0 / len(winners)

        n_games = len(deal_seeds) * len(list(rotations))
        return MultiplayerResult(
            names=agent_names,
            n_games=n_games,
            n_deals=len(deal_seeds),
            wins=wins,
            shared_wins=shared,
            mean_score={n: float(np.mean(scores[n])) for n in agent_names},
            seat_mean_score={
                n: [
                    float(np.mean(seat_scores[n][k])) if seat_scores[n][k] else float("nan")
                    for k in range(p)
                ]
                for n in agent_names
            },
            draws=draws,
        )


@dataclass
class MultiplayerTournamentResult:
    """Results of every P-agent table drawn from a larger pool."""

    names: list[str]
    tables: list[MultiplayerResult]

    def standings(self) -> list[dict[str, float | int | str]]:
        """Per-agent totals across every table it sat at, best first."""
        rows = []
        for n in self.names:
            games = wins = 0.0
            score_sum = 0.0
            n_tables = 0
            for t in self.tables:
                if n not in t.names:
                    continue
                n_tables += 1
                games += t.n_games
                wins += t.wins[n] + t.shared_wins[n]
                score_sum += t.mean_score[n] * t.n_games
            rows.append(
                {
                    "name": n,
                    "tables": n_tables,
                    "games": int(games),
                    "winrate": wins / games if games else 0.0,
                    "mean_score": score_sum / games if games else float("nan"),
                }
            )
        return sorted(rows, key=lambda r: (-r["winrate"], r["mean_score"]))


def multiplayer_round_robin(
    agents: dict[str, Agent],
    rules: RuleConfig,
    n_deals: int = 30,
    seed: int = 12345,
) -> MultiplayerTournamentResult:
    """Play every combination of ``rules.num_players`` agents from the pool.

    Each table is a seat-rotated :class:`MultiplayerArena` on the same seeded
    deals, so every agent faces the same cards at every table it joins.
    """
    p = rules.num_players
    names = list(agents)
    if len(names) < p:
        raise ValueError(
            f"A {p}-player tournament needs at least {p} agents, got {len(names)}"
        )
    arena = MultiplayerArena(rules=rules, n_deals=n_deals, seed=seed)
    tables = [
        arena.play([agents[n] for n in combo], list(combo))
        for combo in itertools.combinations(names, p)
    ]
    return MultiplayerTournamentResult(names=names, tables=tables)


def format_multiplayer_standings(res: MultiplayerTournamentResult) -> str:
    """Render tournament standings as a markdown table."""
    lines = [
        "| rank | agent | tables | games | winrate | mean score |",
        "|---:|:---|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(res.standings(), start=1):
        lines.append(
            f"| {rank} | {r['name']} | {r['tables']} | {r['games']} | "
            f"{r['winrate'] * 100:.1f}% | {r['mean_score']:.2f} |"
        )
    return "\n".join(lines)


def format_multiplayer_table(res: MultiplayerResult) -> str:
    """Render a MultiplayerResult as a markdown leaderboard."""
    p = len(next(iter(res.seat_mean_score.values()))) if res.seat_mean_score else 0
    seat_cols = "".join(f" seat{k} |" for k in range(p))
    lines = [
        f"| rank | agent | winrate | mean score |{seat_cols}",
        "|---:|:---|---:|---:|" + "---:|" * p,
    ]
    for rank, (name, wr, ms) in enumerate(res.ranking(), start=1):
        seats = "".join(f" {v:.2f} |" for v in res.seat_mean_score.get(name, []))
        lines.append(f"| {rank} | {name} | {wr * 100:.1f}% | {ms:.2f} |{seats}")
    lines.append("")
    lines.append(
        f"{res.n_games} games over {res.n_deals} deals "
        f"(each deal replayed in every seat rotation); {res.draws} tied for best."
    )
    return "\n".join(lines)
