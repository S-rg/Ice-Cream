"""Round-robin tournaments for any number of players, with ratings.

Two-player games: every pair of agents plays a seat-rotated match
(:func:`tabletop_rl.arena.play.evaluate`); the result is a payoff matrix of win
rates, Elo ratings, and mean returns.

More players: every combination of ``num_players`` distinct agents (or
``tables`` random ones when there are many) plays seat-rotated deals; each game's
finishing order updates Plackett–Luce ratings
(:class:`tabletop_rl.arena.ratings.PlackettLuceRatings`).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from tabletop_rl.agents.base import Agent
from tabletop_rl.arena.play import evaluate, play_game
from tabletop_rl.arena.ratings import PlackettLuceRatings, elo_from_results, ranks_from_returns
from tabletop_rl.core.game import Game


@dataclass
class TournamentResult:
    names: list[str]
    win_rate: np.ndarray  # [M] overall
    mean_return: np.ndarray  # [M]
    games: np.ndarray  # [M]
    payoff: Optional[np.ndarray] = None  # [M, M] row's win rate against column (two-player games)
    elo: dict[str, float] = field(default_factory=dict)
    ratings: Optional[PlackettLuceRatings] = None

    def leaderboard(self) -> str:
        if self.payoff is not None:
            order = sorted(range(len(self.names)), key=lambda i: -self.elo[self.names[i]])
            rows = [f"{'rank':>4s}  {'agent':28s} {'elo':>7s} {'win rate':>9s} {'mean return':>12s}"]
            for r, i in enumerate(order, 1):
                rows.append(f"{r:4d}  {self.names[i]:28s} {self.elo[self.names[i]]:7.0f} {self.win_rate[i]:9.3f} "
                            f"{self.mean_return[i]:12.4f}")
            return "\n".join(rows)
        assert self.ratings is not None
        rows = [f"{'rank':>4s}  {'agent':28s} {'ordinal':>8s} {'mu':>6s} {'sigma':>6s} {'win rate':>9s} "
                f"{'mean return':>12s}"]
        for r, (name, rt) in enumerate(self.ratings.leaderboard(self.names), 1):
            i = self.names.index(name)
            rows.append(f"{r:4d}  {name:28s} {rt.ordinal:8.2f} {rt.mu:6.2f} {rt.sigma:6.2f} {self.win_rate[i]:9.3f} "
                        f"{self.mean_return[i]:12.4f}")
        return "\n".join(rows)

    def payoff_table(self) -> str:
        if self.payoff is None:
            return ""
        w = min(32, max(len(n) for n in self.names))
        lines = [" " * (w + 6) + " ".join(f"{f'[{j}]':>6s}" for j in range(len(self.names)))]
        for i, n in enumerate(self.names):
            label = n if len(n) <= w else "..." + n[-(w - 3):]
            lines.append(f"[{i}] {label:{w}s}  " + " ".join(f"{self.payoff[i, j]:6.3f}" for j in range(len(self.names))))
        return "\n".join(lines)


def round_robin(make_game: Callable[[], Game], agents: dict[str, Agent], deals: int = 50, seed: int = 0,
                tables: Optional[int] = None, fixed: Sequence[str] = ()) -> TournamentResult:
    """Play every agent against every other (see the module docstring)."""
    names = list(agents)
    m = len(names)
    n = make_game().spec.num_players
    if m < n:
        raise ValueError(f"A {n}-player tournament needs at least {n} agents, got {m}")
    wins, rets, games = np.zeros(m), np.zeros(m), np.zeros(m)
    if n == 2:
        payoff = np.full((m, m), 0.5)
        results = []
        for i, j in itertools.combinations(range(m), 2):
            r = evaluate(make_game, [agents[names[i]], agents[names[j]]], deals=deals, seed=seed)
            payoff[i, j], payoff[j, i] = r.win_rate[0], r.win_rate[1]
            results.append((i, j, float(r.win_rate[0])))
            for k, idx in enumerate((i, j)):
                wins[idx] += r.win_rate[k] * r.games
                rets[idx] += r.mean_return[k] * r.games
                games[idx] += r.games
        g = np.maximum(games, 1)
        return TournamentResult(names, wins / g, rets / g, games, payoff, elo_from_results(names, results))

    ratings = PlackettLuceRatings()
    for f in fixed:
        ratings.add(f, fixed=True)
    combos = list(itertools.combinations(range(m), n))
    rng = np.random.default_rng(seed)
    if tables is not None and tables < len(combos):
        combos = [combos[int(k)] for k in rng.choice(len(combos), size=tables, replace=False)]
    game = make_game()
    for t, combo in enumerate(combos):
        for d in range(deals):
            for shift in range(n):
                seat_of = [combo[(s + shift) % n] for s in range(n)]
                rec = play_game(game, [agents[names[i]] for i in seat_of], seed=seed + 7919 * t + d)
                ranks = ranks_from_returns(rec.returns)
                ratings.update([names[i] for i in seat_of], ranks)
                best = [s for s in range(n) if ranks[s] == 0]
                for s, i in enumerate(seat_of):
                    wins[i] += (1.0 / len(best)) if s in best else 0.0
                    rets[i] += rec.returns[s]
                    games[i] += 1
    g = np.maximum(games, 1)
    return TournamentResult(names, wins / g, rets / g, games, ratings=ratings)
