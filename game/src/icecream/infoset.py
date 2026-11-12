"""InfoSet: structured record of legal information available to one seat."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
from icecream._core.cards import (
    COPIES_PER_RANK,
    EMPTY,
    NONE_CARD,
    NUM_RANKS,
    UNKNOWN,
    VALUES,
)
from icecream._core.events import PublicEvent

INFOSET_SCHEMA_VERSION = 1

_VALUES_F = [float(v) for v in VALUES]


@dataclass(frozen=True)
class InfoSet:
    """Legal knowledge for a single seat. All player indices are relative to `seat`."""

    seat: int
    num_players: int
    max_slots: int
    phase: int
    drawn: int  # card rank or NONE_CARD
    discard_top: int  # card rank or NONE_CARD
    known: np.ndarray  # int8 [P_rel, S]
    peeked_by: np.ndarray  # bool [P_rel, S, P_rel_viewer]
    discard_counts: np.ndarray  # int8 [13]
    draw_pile_size: int
    pending: Optional[tuple]  # relative indices (own_s, rel_opp, opp_s) or None
    stop_caller: Optional[int]  # relative seat or None
    turn: int
    turns_left: Optional[int]
    recent_events: tuple[PublicEvent, ...]
    # Public penalty points per relative seat (wrong matches on a full hand),
    # part of each final score. None is read as all zeros.
    penalty_points: Optional[np.ndarray] = None

    # The helpers below are called many times per decision (observation
    # encoders, reward shaping, bots), so each InfoSet computes them once and
    # caches the result on the instance. An InfoSet is a snapshot: its arrays
    # are fresh copies made by Game.infoset() and are never mutated afterwards.

    def _cached(self, name: str, compute: Any) -> Any:
        cache = self.__dict__.get("_helper_cache")
        if cache is None:
            cache = {}
            object.__setattr__(self, "_helper_cache", cache)
        if name not in cache:
            cache[name] = compute()
        return cache[name]

    def _unseen_counts(self) -> np.ndarray:
        counts = np.full(NUM_RANKS, COPIES_PER_RANK, dtype=np.int8) - self.discard_counts
        # Subtract cards this seat knows in any player's grid
        known = self.known.ravel()
        ranks = known[(known >= 0) & (known < NUM_RANKS)]
        counts -= np.bincount(ranks, minlength=NUM_RANKS).astype(np.int8)
        # If drawn card is known to this seat, subtract it
        if 0 <= self.drawn < NUM_RANKS:
            counts[self.drawn] -= 1
        return np.maximum(counts, 0)

    def unseen_counts(self) -> np.ndarray:
        """Return counts of unseen cards of each rank (4 - discard - known in grids)."""
        return self._cached("unseen_counts", self._unseen_counts).copy()

    def _unseen_distribution(self) -> np.ndarray:
        counts = self._cached("unseen_counts", self._unseen_counts).astype(np.float32)
        total = np.sum(counts)
        if total <= 0:
            return np.full(NUM_RANKS, 1.0 / NUM_RANKS, dtype=np.float32)
        return counts / total

    def unseen_distribution(self) -> np.ndarray:
        """Return empirical probability distribution over unseen ranks."""
        return self._cached("unseen_distribution", self._unseen_distribution).copy()

    def expected_rank_value(self) -> float:
        """Expected point value of an unseen card."""
        return self._cached(
            "expected_rank_value",
            lambda: float(
                np.sum(self._cached("unseen_distribution", self._unseen_distribution) * VALUES)
            ),
        )

    def expected_score(self, rel_player: int) -> float:
        """Expected score of player `rel_player` given known cards and unseen counts."""
        exp_val = self.expected_rank_value()
        score = 0.0
        for card in self.known[rel_player, : self.max_slots].tolist():
            if card == EMPTY:
                continue
            elif card == UNKNOWN:
                score += exp_val
            elif 0 <= card < NUM_RANKS:
                score += _VALUES_F[card]
        if self.penalty_points is not None:
            score += float(self.penalty_points[rel_player])
        return score
