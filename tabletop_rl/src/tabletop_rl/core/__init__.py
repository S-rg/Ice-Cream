"""The game protocol, observation spaces, batching and the game registry."""

from tabletop_rl.core.game import (
    CHANCE,
    TERMINAL,
    Game,
    GameSpec,
    MissingCapability,
    absolute_returns,
    capabilities_of,
    relative_returns,
    require,
    resolve_chance,
)
from tabletop_rl.core.registry import GAME_REGISTRY, game_factory, make, register_game
from tabletop_rl.core.spaces import Box, Dict, Discrete, Entities, Space
from tabletop_rl.core.vec import VecGame, VecStep

__all__ = [
    "CHANCE", "TERMINAL", "Game", "GameSpec", "MissingCapability", "capabilities_of", "require",
    "resolve_chance", "relative_returns", "absolute_returns", "GAME_REGISTRY", "make",
    "register_game", "game_factory", "Box", "Dict", "Discrete", "Entities", "Space",
    "VecGame", "VecStep",
]
