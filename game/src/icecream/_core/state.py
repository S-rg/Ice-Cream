"""GameState data structure holding all simulation state."""

from __future__ import annotations

import numpy as np
from icecream._core.cards import EMPTY, NONE_CARD, NUM_RANKS, UNKNOWN
from icecream._core.phases import Phase


class GameState:
    __slots__ = (
        "grids",
        "known",
        "peeked_by",
        "draw_pile",
        "discard",
        "discard_counts",
        "phase",
        "current",
        "turn_actor",
        "drawn",
        "pending",
        "last_discard",
        "last_discarder",
        "stop_caller",
        "turn",
        "turns_left",
        "react_queue",
        "rng",
    )

    def __init__(
        self,
        grids: np.ndarray,
        known: np.ndarray,
        peeked_by: np.ndarray,
        draw_pile: list[int],
        discard: list[int],
        discard_counts: np.ndarray,
        phase: int,
        current: int,
        turn_actor: int,
        drawn: int,
        pending: tuple | None,
        last_discard: int,
        last_discarder: int,
        stop_caller: int | None,
        turn: int,
        turns_left: int | None,
        react_queue: list[int],
        rng: np.random.Generator,
    ) -> None:
        self.grids = grids
        self.known = known
        self.peeked_by = peeked_by
        self.draw_pile = draw_pile
        self.discard = discard
        self.discard_counts = discard_counts
        self.phase = phase
        self.current = current
        self.turn_actor = turn_actor
        self.drawn = drawn
        self.pending = pending
        self.last_discard = last_discard
        self.last_discarder = last_discarder
        self.stop_caller = stop_caller
        self.turn = turn
        self.turns_left = turns_left
        self.react_queue = react_queue
        self.rng = rng

    def copy(self) -> GameState:
        """Create a fast independent copy of the state for search."""
        new_rng = np.random.default_rng()
        new_rng.bit_generator.state = self.rng.bit_generator.state.copy()
        return GameState(
            grids=self.grids.copy(),
            known=self.known.copy(),
            peeked_by=self.peeked_by.copy(),
            draw_pile=list(self.draw_pile),
            discard=list(self.discard),
            discard_counts=self.discard_counts.copy(),
            phase=self.phase,
            current=self.current,
            turn_actor=self.turn_actor,
            drawn=self.drawn,
            pending=self.pending,
            last_discard=self.last_discard,
            last_discarder=self.last_discarder,
            stop_caller=self.stop_caller,
            turn=self.turn,
            turns_left=self.turns_left,
            react_queue=list(self.react_queue),
            rng=new_rng,
        )
