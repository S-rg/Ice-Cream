"""The Agent interface: anything that can sit at a table and choose actions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

import numpy as np

from tabletop_rl.core.game import Game, GameSpec


@dataclass(frozen=True)
class AgentCaps:
    stateful: bool = False  # keeps memory between its decisions (reset at each game)
    stochastic: bool = True
    needs_game: bool = False  # reads ctx.game (search agents); must only use what its player may know
    batched: bool = False  # implements act_batch


@dataclass
class DecisionContext:
    player: int
    spec: GameSpec
    rng: np.random.Generator
    game: Optional[Game] = None
    """The live game, given to agents with ``caps.needs_game``. Hidden-information
    agents must only reach other states through ``game.determinize(player, rng)``."""


class Agent(ABC):
    caps: ClassVar[AgentCaps] = AgentCaps()
    name: str = ""

    def reset(self, player: int, spec: GameSpec, seed: int) -> None:
        """Called at the start of every game."""
        self.player = player
        self.spec = spec
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def act(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> int:
        """Choose a legal action."""

    def action_probs(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> Optional[np.ndarray]:
        """The agent's mixed strategy here, if it can say (used by exploitability)."""
        return None

    def copy(self) -> "Agent":
        """A fresh copy for another seat (shares weights, not per-game memory)."""
        import copy

        return copy.copy(self)


class BatchedAgent(Agent):
    caps: ClassVar[AgentCaps] = AgentCaps(batched=True)

    @abstractmethod
    def act_batch(self, obs: list[Any], masks: np.ndarray, players: np.ndarray) -> np.ndarray:
        ...


def sample_from_logits(logits: np.ndarray, mask: np.ndarray, temperature: float,
                       rng: np.random.Generator) -> int:
    legal = np.flatnonzero(mask)
    if len(legal) == 0:
        raise RuntimeError("no legal action")
    if temperature <= 0:
        return int(legal[np.argmax(logits[legal])])
    z = (logits[legal] - logits[legal].max()) / temperature
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(legal, p=p))


def masked_softmax(logits: np.ndarray, mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    out = np.zeros_like(logits, dtype=np.float64)
    legal = np.flatnonzero(mask)
    if temperature <= 0:
        out[legal[np.argmax(logits[legal])]] = 1.0
        return out
    z = (logits[legal] - logits[legal].max()) / temperature
    p = np.exp(z)
    out[legal] = p / p.sum()
    return out
