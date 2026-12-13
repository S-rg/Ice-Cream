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


class SeatAgent(Agent):
    """One agent per seat behind a single name: plays ``agents[player]`` in seat
    ``player`` (a checkpoint trained with a separate policy for each seat)."""

    def __init__(self, agents: list[Agent], name: str = "") -> None:
        self.agents = list(agents)
        self.name = name
        self.current = self.agents[0]

    @property
    def caps(self) -> AgentCaps:  # type: ignore[override]
        return self.current.caps

    def reset(self, player: int, spec: GameSpec, seed: int) -> None:
        super().reset(player, spec, seed)
        if not 0 <= player < len(self.agents):
            raise ValueError(f"{self.name or 'this agent'} has policies for {len(self.agents)} seats, "
                             f"not seat {player}")
        self.current = self.agents[player]
        self.current.reset(player, spec, seed)

    def act(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> int:
        return self.current.act(obs, mask, ctx)

    def action_probs(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> Optional[np.ndarray]:
        return self.agents[ctx.player].action_probs(obs, mask, ctx)

    def copy(self) -> "SeatAgent":
        return SeatAgent([a.copy() for a in self.agents], self.name)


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
