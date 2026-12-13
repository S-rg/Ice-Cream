"""The game protocol every environment implements.

A :class:`Game` is one running game: turn-based, any number of players, with a
fixed set of ``num_actions`` discrete actions of which a legal subset is
available at each decision. Players are numbered ``0 .. num_players - 1``.

Required methods: ``reset``, ``current_player``, ``legal_mask``, ``step``,
``is_terminal``, ``returns`` and ``observation``.

Optional capabilities unlock more algorithms. Override a method and it is
detected automatically (see :func:`capabilities_of`):

==================== ================================================ ==========================================
capability            method(s)                                        used by
==================== ================================================ ==========================================
``clone``             ``clone()``                                      MCTS, AlphaZero, CFR family, exploitability
``explicit_chance``   ``chance_outcomes()``, ``apply_chance(o)``       exact CFR, expectimax search, exploitability
``determinize``       ``determinize(player, rng)``                     PIMC / IS-MCTS on hidden-information games
``state_observation`` ``state_observation()``                          centralised (privileged) critics, ESCHER
``infostate_key``     ``infostate_key(player)``                        tabular CFR / MCCFR / Q-learning
``observation_text``  ``observation_text(player)``                     LLM agents
``potential``         ``potential(player)``                            potential-based reward shaping
``aux_targets``       ``aux_targets(player)``                          auxiliary losses (e.g. belief prediction)
==================== ================================================ ==========================================

Chance: a game may resolve chance inside ``reset``/``step`` (sampled with its
own RNG), or expose chance nodes: ``current_player()`` returns :data:`CHANCE`,
``chance_outcomes()`` lists ``(outcome, probability)`` and ``apply_chance``
applies one. :func:`resolve_chance` samples through chance nodes for code that
only wants decision points.

Returns are utilities, **higher is better**, one per player, valid once
``is_terminal()``.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from tabletop_rl.core.spaces import Space

CHANCE = -1
TERMINAL = -2

CAPABILITIES = (
    "clone",
    "explicit_chance",
    "determinize",
    "state_observation",
    "infostate_key",
    "observation_text",
    "potential",
    "aux_targets",
)


@dataclass(frozen=True)
class GameSpec:
    """Static description of a game, shared by every instance with the same settings."""

    name: str
    num_players: int
    num_actions: int
    obs_space: Space
    privileged_space: Optional[Space] = None
    perfect_information: bool = False
    max_game_length: Optional[int] = None
    version: int = 1
    params: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_players": self.num_players,
            "num_actions": self.num_actions,
            "obs_space": self.obs_space.describe(),
            "privileged_space": self.privileged_space.describe() if self.privileged_space else None,
            "perfect_information": self.perfect_information,
            "version": self.version,
            "params": self.params,
        }

    def spec_hash(self) -> str:
        """Short hash of everything that changes action or observation layouts."""
        blob = json.dumps(self.describe(), sort_keys=True, default=str).encode()
        return hashlib.sha1(blob).hexdigest()[:8]

    def __hash__(self) -> int:
        return hash(self.spec_hash())


class Game(ABC):
    """One game in progress. Subclass it and implement the abstract methods."""

    spec: GameSpec

    # ----------------------------------------------------------- required

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> None:
        """Start a new game."""

    @abstractmethod
    def current_player(self) -> int:
        """The player to act, :data:`CHANCE` at a chance node, :data:`TERMINAL` when over."""

    @abstractmethod
    def legal_mask(self) -> np.ndarray:
        """``bool[num_actions]``: the actions the current player may take."""

    @abstractmethod
    def step(self, action: int) -> None:
        """Apply the current player's action."""

    @abstractmethod
    def is_terminal(self) -> bool:
        ...

    @abstractmethod
    def returns(self) -> np.ndarray:
        """``float[num_players]`` utilities (higher is better), valid at the end."""

    @abstractmethod
    def observation(self, player: int) -> Any:
        """What ``player`` observes now, an element of ``spec.obs_space``."""

    # ----------------------------------------------------------- optional

    def clone(self) -> "Game":
        raise NotImplementedError

    def chance_outcomes(self) -> list[tuple[int, float]]:
        raise NotImplementedError

    def apply_chance(self, outcome: int) -> None:
        raise NotImplementedError

    def determinize(self, player: int, rng: np.random.Generator) -> "Game":
        """A full game state consistent with everything ``player`` knows, sampled."""
        raise NotImplementedError

    def state_observation(self) -> np.ndarray:
        """Everything about the state (hidden information included), for critics."""
        raise NotImplementedError

    def infostate_key(self, player: int) -> str:
        """A hashable key identical for states ``player`` cannot tell apart."""
        raise NotImplementedError

    def observation_text(self, player: int) -> str:
        raise NotImplementedError

    def potential(self, player: int) -> float:
        """A heuristic estimate of ``player``'s eventual return, for reward shaping."""
        raise NotImplementedError

    def aux_targets(self, player: int) -> dict[str, np.ndarray]:
        """Targets for the network's auxiliary heads, by head name."""
        raise NotImplementedError

    def action_name(self, action: int) -> str:
        return str(int(action))

    # ----------------------------------------------------------- helpers

    @property
    def num_players(self) -> int:
        return self.spec.num_players

    @property
    def num_actions(self) -> int:
        return self.spec.num_actions

    def is_chance_node(self) -> bool:
        return self.current_player() == CHANCE

    def legal_actions(self) -> np.ndarray:
        return np.flatnonzero(self.legal_mask())


_METHODS = {
    "clone": ("clone",),
    "explicit_chance": ("chance_outcomes", "apply_chance"),
    "determinize": ("determinize",),
    "state_observation": ("state_observation",),
    "infostate_key": ("infostate_key",),
    "observation_text": ("observation_text",),
    "potential": ("potential",),
    "aux_targets": ("aux_targets",),
}


def capabilities_of(game: Any) -> frozenset[str]:
    """The optional capabilities ``game`` (an instance or class) implements."""
    cls = game if isinstance(game, type) else type(game)
    caps = set()
    for cap, methods in _METHODS.items():
        if all(
            getattr(cls, m, None) is not None and getattr(cls, m) is not getattr(Game, m, None)
            for m in methods
        ):
            caps.add(cap)
    src = game  # instance attributes may refine what the class offers
    extra = getattr(src, "extra_capabilities", None)
    if extra:
        caps |= set(extra)
    missing = getattr(src, "missing_capabilities", None)
    if missing:
        caps -= set(missing)
    return frozenset(caps)


class MissingCapability(TypeError):
    pass


def require(game: Any, *caps: str, by: str = "this algorithm") -> None:
    """Raise a clear error when ``game`` lacks any of ``caps``."""
    have = capabilities_of(game)
    missing = [c for c in caps if c not in have]
    if missing:
        name = getattr(getattr(game, "spec", None), "name", type(game).__name__)
        raise MissingCapability(
            f"{by} needs the game to implement {', '.join(missing)}; {name} does not. "
            f"See tabletop_rl.core.game for what each capability requires."
        )


def resolve_chance(game: Game, rng: np.random.Generator) -> None:
    """Sample through chance nodes until a decision point or the end."""
    while game.current_player() == CHANCE:
        outcomes = game.chance_outcomes()
        probs = np.asarray([p for _, p in outcomes], dtype=np.float64)
        idx = int(rng.choice(len(outcomes), p=probs / probs.sum()))
        game.apply_chance(outcomes[idx][0])


def relative_returns(returns: np.ndarray, player: int) -> np.ndarray:
    """Returns rotated so index 0 is ``player`` and index k is ``(player + k) % P``."""
    r = np.asarray(returns, dtype=np.float32)
    k = int(player) % len(r)
    return np.concatenate((r[k:], r[:k])) if k else r.copy()  # np.roll, without its overhead


def absolute_returns(rel: np.ndarray, player: int) -> np.ndarray:
    """Inverse of :func:`relative_returns`."""
    r = np.asarray(rel, dtype=np.float32)
    k = (len(r) - int(player) % len(r)) % len(r)
    return np.concatenate((r[k:], r[:k])) if k else r.copy()
