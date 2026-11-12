"""Determinizer: sample full hidden worlds consistent with an InfoSet."""

from __future__ import annotations

import numpy as np

from icecream._core.cards import (
    COPIES_PER_RANK,
    EMPTY,
    NONE_CARD,
    NUM_RANKS,
    UNKNOWN,
)
from icecream._core.config import RuleConfig
from icecream._core.engine import Game
from icecream._core.state import GameState
from icecream.infoset import InfoSet


class Determinizer:
    """Samples full game states consistent with an agent's InfoSet."""

    def __init__(self, infoset: InfoSet, rules: RuleConfig) -> None:
        self.infoset = infoset
        self.rules = rules

    def sample(self, n: int = 1, rng: np.random.Generator | None = None) -> list[Game]:
        """Draw n consistent Game instances."""
        if rng is None:
            rng = np.random.default_rng()

        info = self.infoset
        p_count = self.rules.num_players
        s_count = self.rules.max_slots
        seat = info.seat

        # 1. Determine all remaining unseen cards in the deck
        # Total counts per rank is 4
        unseen_counts = np.full(NUM_RANKS, COPIES_PER_RANK, dtype=np.int8) - info.discard_counts
        # Subtract cards known in grids
        for r_p in range(p_count):
            for s in range(s_count):
                card = info.known[r_p, s]
                if 0 <= card < NUM_RANKS:
                    unseen_counts[card] -= 1
        if 0 <= info.drawn < NUM_RANKS:
            unseen_counts[info.drawn] -= 1

        # Clip to 0 for safety
        unseen_counts = np.maximum(unseen_counts, 0)
        unseen_pool = [
            rank for rank in range(NUM_RANKS) for _ in range(unseen_counts[rank])
        ]

        # 2. Find which slots across all players are UNKNOWN
        unknown_slots: list[tuple[int, int]] = []
        for r_p in range(p_count):
            abs_p = (seat + r_p) % p_count
            for s in range(s_count):
                if info.known[r_p, s] == UNKNOWN:
                    unknown_slots.append((abs_p, s))

        games: list[Game] = []
        for _ in range(n):
            pool = list(unseen_pool)
            rng.shuffle(pool)

            # Build grids [P, S]
            grids = np.full((p_count, s_count), EMPTY, dtype=np.int8)
            for r_p in range(p_count):
                abs_p = (seat + r_p) % p_count
                for s in range(s_count):
                    card = info.known[r_p, s]
                    if card != EMPTY and card != UNKNOWN:
                        grids[abs_p, s] = card

            # Fill unknown slots from shuffled pool
            for abs_p, s in unknown_slots:
                if pool:
                    grids[abs_p, s] = pool.pop()
                else:
                    grids[abs_p, s] = 0  # Fallback if pool exhausted

            # The rest of pool goes to draw_pile
            draw_pile = pool

            # Reconstruct absolute known and peeked_by
            known = np.full((p_count, p_count, s_count), UNKNOWN, dtype=np.int8)
            peeked_by = np.zeros((p_count, s_count, p_count), dtype=bool)

            # Seat knows what it knows
            for r_p in range(p_count):
                abs_p = (seat + r_p) % p_count
                for s in range(s_count):
                    k_val = info.known[r_p, s]
                    known[seat, abs_p, s] = k_val
                    if grids[abs_p, s] == EMPTY:
                        known[:, abs_p, s] = EMPTY

            # Peeked_by map from relative to absolute
            for r_owner in range(p_count):
                abs_owner = (seat + r_owner) % p_count
                for r_viewer in range(p_count):
                    abs_viewer = (seat + r_viewer) % p_count
                    peeked_by[abs_owner, :, abs_viewer] = info.peeked_by[
                        r_owner, :, r_viewer
                    ]

            # Reconstruct pending
            pending = None
            if info.pending is not None:
                own_s, rel_opp, opp_s = info.pending
                opp = (seat + 1 + rel_opp) % p_count
                pending = (own_s, rel_opp, opp_s)

            # Reconstruct stop caller
            stop_caller = None
            if info.stop_caller is not None:
                stop_caller = (seat + info.stop_caller) % p_count

            # Discard pile reconstruction: every card counted in discard_counts
            # (which were taken out of the unseen pool above) is in the pile,
            # with the visible top card last. Order below the top is unknown.
            rest = info.discard_counts.astype(np.int64).copy()
            if 0 <= info.discard_top < NUM_RANKS and rest[info.discard_top] > 0:
                rest[info.discard_top] -= 1
            discard: list[int] = [
                rank for rank in range(NUM_RANKS) for _ in range(int(rest[rank]))
            ]
            rng.shuffle(discard)
            if info.discard_top != NONE_CARD:
                discard.append(int(info.discard_top))

            game = Game(self.rules)
            game.state = GameState(
                grids=grids,
                known=known,
                peeked_by=peeked_by,
                draw_pile=draw_pile,
                discard=discard,
                discard_counts=info.discard_counts.copy(),
                phase=info.phase,
                current=seat,
                turn_actor=seat,
                drawn=info.drawn,
                pending=pending,
                last_discard=info.discard_top,
                last_discarder=-1,
                stop_caller=stop_caller,
                turn=info.turn,
                turns_left=info.turns_left,
                react_queue=[],
                rng=np.random.default_rng(rng.integers(0, 2**31 - 1)),
                penalty_points=(
                    None if info.penalty_points is None
                    else np.roll(info.penalty_points, seat)  # relative -> absolute
                ),
            )
            games.append(game)

        return games
