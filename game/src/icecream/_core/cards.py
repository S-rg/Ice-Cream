"""Card rank definitions, values, and deck creation."""

from __future__ import annotations

import numpy as np

NUM_RANKS = 13
COPIES_PER_RANK = 4
DECK_SIZE = NUM_RANKS * COPIES_PER_RANK  # 52

# Rank index constants
RANK_A = 0
RANK_2 = 1
RANK_3 = 2
RANK_4 = 3
RANK_5 = 4
RANK_6 = 5
RANK_7 = 6
RANK_8 = 7
RANK_9 = 8
RANK_10 = 9
RANK_J = 10
RANK_Q = 11
RANK_K = 12

# Special marker constants
UNKNOWN = np.int8(-1)
EMPTY = np.int8(-2)
NONE_CARD = np.int8(-3)

# Rank names
RANK_NAMES = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]

# Rank values in Ice Cream scoring:
# A=1, 2=2, ..., 10=10, J=11, Q=12, K=-1
VALUES = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1], dtype=np.int8)


def create_deck(rng: np.random.Generator) -> list[int]:
    """Create a standard 52-card deck with 4 copies of each rank, shuffled."""
    deck = [rank for rank in range(NUM_RANKS) for _ in range(COPIES_PER_RANK)]
    rng.shuffle(deck)
    return deck


def card_to_str(card: int) -> str:
    """Return string representation of a card rank or marker."""
    if card == UNKNOWN:
        return "?"
    if card == EMPTY:
        return "."
    if card == NONE_CARD:
        return "-"
    if 0 <= card < NUM_RANKS:
        return RANK_NAMES[card]
    return str(card)


def card_value(card: int) -> int:
    """Return score value of a card rank. EMPTY slots contribute 0."""
    if card == EMPTY or card == UNKNOWN or card == NONE_CARD:
        return 0
    if 0 <= card < NUM_RANKS:
        return int(VALUES[card])
    raise ValueError(f"Invalid card rank for value: {card}")
