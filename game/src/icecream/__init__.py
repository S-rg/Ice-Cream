"""Ice Cream: Pure rules engine, state machine, and observation contract."""

from __future__ import annotations

__version__ = "0.1.0"
ACTION_LAYOUT_VERSION = 1
INFOSET_SCHEMA_VERSION = 1

from icecream._core.actions import ActionLayout
from icecream._core.cards import (
    COPIES_PER_RANK,
    DECK_SIZE,
    EMPTY,
    NONE_CARD,
    NUM_RANKS,
    RANK_7,
    RANK_8,
    RANK_9,
    RANK_10,
    RANK_A,
    RANK_J,
    RANK_K,
    RANK_NAMES,
    RANK_Q,
    UNKNOWN,
    VALUES,
    card_to_str,
    card_value,
    create_deck,
)
from icecream._core.config import RuleConfig
from icecream._core.engine import Game, StepResult
from icecream._core.events import PublicEvent
from icecream._core.phases import N_PHASES, Phase
from icecream.batch import BatchGame, BatchInfoSet, BatchStep
from icecream.determinizer import Determinizer
from icecream.infoset import InfoSet
from icecream.players import HeuristicPlayer, Player, RandomPlayer
from icecream.referee import GameResult, play_game
from icecream.replay import (
    ReplayFrame,
    SavedGame,
    load_replay,
    record_game,
    reconstruct_frames,
    save_replay,
)

__all__ = [
    "__version__",
    "ACTION_LAYOUT_VERSION",
    "INFOSET_SCHEMA_VERSION",
    "RuleConfig",
    "Game",
    "StepResult",
    "BatchGame",
    "BatchInfoSet",
    "BatchStep",
    "InfoSet",
    "ActionLayout",
    "Determinizer",
    "Player",
    "play_game",
    "GameResult",
    "SavedGame",
    "ReplayFrame",
    "record_game",
    "load_replay",
    "save_replay",
    "reconstruct_frames",
    "RandomPlayer",
    "HeuristicPlayer",
    "PublicEvent",
    "Phase",
    "N_PHASES",
    "EMPTY",
    "UNKNOWN",
    "NONE_CARD",
    "NUM_RANKS",
    "COPIES_PER_RANK",
    "DECK_SIZE",
    "VALUES",
    "RANK_NAMES",
    "RANK_A",
    "RANK_7",
    "RANK_8",
    "RANK_9",
    "RANK_10",
    "RANK_J",
    "RANK_Q",
    "RANK_K",
    "card_value",
    "card_to_str",
    "create_deck",
]
