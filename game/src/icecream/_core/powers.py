"""Power handler registry for power cards."""

from __future__ import annotations

from typing import Callable
from icecream._core.cards import (
    RANK_7,
    RANK_8,
    RANK_9,
    RANK_10,
    RANK_J,
    RANK_Q,
)
from icecream._core.phases import Phase
from icecream._core.state import GameState

PowerHandler = Callable[[GameState], int]


def handle_peek_own(state: GameState) -> int:
    return Phase.POWER_PEEK_OWN


def handle_peek_other(state: GameState) -> int:
    return Phase.POWER_PEEK_OTHER


def handle_swap_blind(state: GameState) -> int:
    return Phase.POWER_SWAP_BLIND


def handle_q_select(state: GameState) -> int:
    return Phase.POWER_Q_SELECT


POWER_HANDLERS: dict[int, PowerHandler] = {
    RANK_7: handle_peek_own,
    RANK_8: handle_peek_own,
    RANK_9: handle_peek_other,
    RANK_10: handle_peek_other,
    RANK_J: handle_swap_blind,
    RANK_Q: handle_q_select,
}


def get_power_phase(rank: int) -> int | None:
    """Return the phase corresponding to a power rank, or None if not a power card."""
    handler = POWER_HANDLERS.get(rank)
    if handler is not None:
        return handler(None)  # Handler returns the target phase
    return None
