"""Free-for-all skill ratings: the Weng–Lin Bayesian Plackett–Luce model.

Elo rates two-player results. An n-player game ends with a finishing order
(highest return first), and :class:`PlackettLuceRatings` updates everyone at
the table from that order in one step. Each member has a skill
estimate ``mu`` and an uncertainty ``sigma``. The leaderboard ranks by the
conservative ``ordinal = mu - 3 * sigma``, so a member needs both a good record
and enough games to rank highly.

This is Algorithm 4 of Weng & Lin, "A Bayesian Approximation Method for Online
Ranking", JMLR 12 (2011), the model the ``openskill`` package implements, with
its defaults (``mu = 25``, ``sigma = 25/3``, ``beta = sigma/2``) and the
additive dynamics term ``tau``. ``tau`` re-inflates ``sigma`` slightly before every
game, so ratings keep tracking learners whose strength changes as they train.

A member marked ``fixed`` (by default the first anchor, such as ``random``, at
``mu = 25``) takes part in every update but is never changed itself. That pins
the scale: a rating means the same thing in round 10 and round 10,000, and in
two different runs, and "above 25" reads as "stronger than the anchor". It gets a small
``sigma`` (1.0) so the others' updates treat its strength as well known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

DEFAULT_MU = 25.0
DEFAULT_SIGMA = 25.0 / 3.0
FIXED_SIGMA = 1.0


@dataclass
class Rating:
    mu: float = DEFAULT_MU
    sigma: float = DEFAULT_SIGMA
    games: int = 0
    fixed: bool = False

    @property
    def ordinal(self) -> float:
        # A fixed member's skill is known by definition, so it ranks at its mu.
        return self.mu if self.fixed else self.mu - 3.0 * self.sigma

    def to_dict(self) -> dict[str, float | int | bool]:
        return {"mu": self.mu, "sigma": self.sigma, "games": self.games, "fixed": self.fixed}

    @classmethod
    def from_dict(cls, d: dict) -> "Rating":
        return cls(float(d["mu"]), float(d["sigma"]), int(d.get("games", 0)), bool(d.get("fixed", False)))


def ranks_from_returns(returns: Sequence[float]) -> list[int]:
    """Finishing ranks from game returns: the highest return is rank 0; ties share a rank."""
    order = sorted(set(float(r) for r in returns), reverse=True)
    return [order.index(float(r)) for r in returns]


class PlackettLuceRatings:
    def __init__(
        self,
        mu: float = DEFAULT_MU,
        sigma: float = DEFAULT_SIGMA,
        beta: float | None = None,
        tau: float | None = None,
        kappa: float = 1e-4,
    ) -> None:
        self.mu = mu
        self.sigma = sigma
        self.beta = sigma / 2.0 if beta is None else beta
        self.tau = mu / 300.0 if tau is None else tau
        self.kappa = kappa
        self.table: dict[str, Rating] = {}

    # ------------------------------------------------------------ members

    def add(self, member: str, mu: float | None = None, sigma: float | None = None,
            fixed: bool = False) -> Rating:
        if member not in self.table:
            if sigma is None:
                sigma = FIXED_SIGMA if fixed else self.sigma
            self.table[member] = Rating(self.mu if mu is None else mu, sigma, 0, fixed)
        return self.table[member]

    def get(self, member: str) -> Rating:
        return self.table.get(member) or self.add(member)

    def leaderboard(self, members: Iterable[str] | None = None) -> list[tuple[str, Rating]]:
        keys = list(self.table) if members is None else list(members)
        return sorted(((k, self.get(k)) for k in keys), key=lambda kv: -kv[1].ordinal)

    # ------------------------------------------------------------- update

    def update(self, members: Sequence[str], ranks: Sequence[int]) -> None:
        """Update every member of one game from its finishing ranks (0 = best).

        Members must be distinct; tied members share a rank.
        """
        if len(set(members)) != len(members):
            raise ValueError(f"a game's members must be distinct, got {list(members)}")
        if len(members) < 2:
            return
        rs = [self.get(m) for m in members]
        mus = [r.mu for r in rs]
        # Dynamics: let a moving target's uncertainty grow a little each game.
        sig2 = [r.sigma**2 + (0.0 if r.fixed else self.tau**2) for r in rs]
        n = len(members)
        c = math.sqrt(sum(s2 + self.beta**2 for s2 in sig2))
        # Work in log space: x = mu / c, and log_sum_q[q] is the log-sum-exp of
        # x over everyone who finished at q's rank or worse. Each probability
        # p = exp(x_i - log_sum_q[q]) then stays in (0, 1] for any ratings,
        # where exp(mu / c) itself can overflow, or underflow to a zero sum.
        x = [m / c for m in mus]

        def _lse(vals: list[float]) -> float:
            top = max(vals)
            return top + math.log(sum(math.exp(v - top) for v in vals))

        log_sum_q = [_lse([x[i] for i in range(n) if ranks[i] >= ranks[q]]) for q in range(n)]
        a = [sum(1 for i in range(n) if ranks[i] == ranks[q]) for q in range(n)]

        new: list[tuple[float, float]] = []
        for i in range(n):
            omega = 0.0
            delta = 0.0
            for q in range(n):
                if ranks[q] > ranks[i]:
                    continue
                p = math.exp(x[i] - log_sum_q[q])
                omega += ((1.0 - p) if q == i else -p) / a[q]
                delta += p * (1.0 - p) / a[q]
            gamma = math.sqrt(sig2[i]) / c
            omega *= sig2[i] / c
            delta *= gamma * sig2[i] / c**2
            new.append((mus[i] + omega, math.sqrt(sig2[i] * max(1.0 - delta, self.kappa))))

        for r, (mu, sigma) in zip(rs, new):
            r.games += 1
            if not r.fixed:
                r.mu, r.sigma = mu, sigma

    # -------------------------------------------------------- persistence

    def to_dict(self) -> dict[str, dict]:
        return {k: r.to_dict() for k, r in self.table.items()}

    def load_dict(self, d: dict[str, dict]) -> None:
        self.table = {k: Rating.from_dict(v) for k, v in d.items()}


def elo_from_results(names: Sequence[str], results: Iterable[tuple[int, int, float]], k: float = 16.0,
                     base: float = 1200.0, passes: int = 20) -> dict[str, float]:
    """Elo ratings from two-player results ``(i, j, score of i)`` (1 win, 0.5 draw, 0 loss).

    The results are replayed ``passes`` times (in order) so the ratings settle
    regardless of the order games were played in.
    """
    results = list(results)
    elo = {n: base for n in names}
    for _ in range(max(1, passes)):
        for i, j, s in results:
            a, b = names[i], names[j]
            exp = 1.0 / (1.0 + 10.0 ** ((elo[b] - elo[a]) / 400.0))
            elo[a] += k * (s - exp)
            elo[b] -= k * (s - exp)
    return elo

