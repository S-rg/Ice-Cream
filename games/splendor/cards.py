"""The card and noble tables for Splendor.

Both are read from ``base_game.csv`` next to this file: ``Development`` rows are the 90 cards,
``Noble`` rows are the 10 nobles.

To play with a different set, pass another file in the same format to ``load_cards`` and ``load_nobles``, or pass
``cards=`` and ``nobles=`` lists of the same shape to ``Splendor``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

COLORS = ("white", "blue", "green", "red", "black")
GOLD = 5  # token index of the wildcard
TOKEN_NAMES = COLORS + ("gold",)
SHORT = "wbgrk*"
_NAMES = tuple(c.capitalize() for c in COLORS)  # as spelled in the CSV columns


class Card(NamedTuple):
    tier: int  # 0, 1, 2
    bonus: int  # colour index 0..4
    points: int
    cost: tuple[int, int, int, int, int]  # by colour index


class Noble(NamedTuple):
    points: int
    need: tuple[int, int, int, int, int]  # bonuses (purchased cards) needed, by colour index


BASE_GAME_CSV = Path(__file__).with_name("base_game.csv")


def _rows(path: str | Path, record_type: str) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return [row for row in csv.DictReader(f) if row["Record_Type"].strip() == record_type]


def _by_colour(row: dict[str, str], prefix: str) -> tuple[int, int, int, int, int]:
    return tuple(int(row[f"{prefix}_{name}"] or 0) for name in _NAMES)  # type: ignore[return-value]


def load_cards(path: str | Path = BASE_GAME_CSV) -> list[Card]:
    """The ``Development`` rows: Level (1-3), Bonus_Color, Prestige_Points and Cost_<Colour>, in file order."""
    return [
        Card(
            tier=int(row["Level"]) - 1,
            bonus=_NAMES.index(row["Bonus_Color"].strip().capitalize()),
            points=int(row["Prestige_Points"]),
            cost=_by_colour(row, "Cost"),
        )
        for row in _rows(path, "Development")
    ]


def load_nobles(path: str | Path = BASE_GAME_CSV) -> list[Noble]:
    """The ``Noble`` rows: Prestige_Points and Requirement_<Colour>, in file order."""
    return [Noble(int(row["Prestige_Points"]), _by_colour(row, "Requirement")) for row in _rows(path, "Noble")]


CARDS = load_cards()
NOBLES = load_nobles()
