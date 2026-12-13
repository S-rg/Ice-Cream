"""Who sits in each seat of a training game.

An :class:`OpponentProvider` is called whenever a game starts and returns one
controller per seat: :data:`LEARNER` for a seat the learner plays (and learns
from), or an :class:`~tabletop_rl.agents.Agent` for a frozen opponent. Every
game-playing algorithm takes one, which is how any of them can learn by playing
against other agents:

- :class:`SelfPlay`: the learner plays every seat.
- :class:`FixedOpponents`: the learner plays some seats; fixed agents play the rest.
- :class:`SnapshotLeague`: per seat, the learner itself, a frozen past snapshot of it,
  or an anchor agent, with configured probabilities (opponent sampling can be
  uniform or prioritised by how often each snapshot beats the learner).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from tabletop_rl.agents.base import Agent

LEARNER = 0


class OpponentProvider:
    def lineup(self, env: int, num_players: int, rng: np.random.Generator) -> list[Any]:
        raise NotImplementedError

    def __call__(self, env: int, rng: np.random.Generator) -> list[Any]:
        return self.lineup(env, self.num_players, rng)

    num_players: int = 2

    def bind(self, num_players: int) -> "OpponentProvider":
        self.num_players = num_players
        return self

    def on_result(self, controllers: list[Any], returns: np.ndarray) -> None:
        """Told the result of every finished training game (for prioritised sampling)."""


class SelfPlay(OpponentProvider):
    def lineup(self, env, num_players, rng):
        return [LEARNER] * num_players


class FixedOpponents(OpponentProvider):
    """The learner takes ``learner_seats`` seats (chosen at random each game); each other seat
    gets an agent drawn uniformly from ``agents``."""

    def __init__(self, agents: Sequence[Agent], learner_seats: int = 1) -> None:
        if not agents:
            raise ValueError("FixedOpponents needs at least one agent")
        self.agents = list(agents)
        self.learner_seats = int(learner_seats)

    def lineup(self, env, num_players, rng):
        seats = set(rng.choice(num_players, size=min(self.learner_seats, num_players), replace=False).tolist())
        return [LEARNER if s in seats else self.agents[int(rng.integers(len(self.agents)))]
                for s in range(num_players)]


@dataclass
class _Snapshot:
    name: str
    agents: list[Agent]
    wins: float = 1.0  # pseudo-counts for prioritised sampling
    games: float = 2.0


@dataclass
class LeagueConfig:
    """The ``league:`` block of an experiment config."""

    snapshot_every: int = 200_000
    max_snapshots: int = 10
    self_play_ratio: float = 0.5
    historical_ratio: float = 0.3
    anchor_ratio: float = 0.2
    anchors: list[Any] = field(default_factory=lambda: ["random"])
    prioritized: bool = False  # PFSP: favour snapshots the learner loses to
    temperature: Optional[float] = None  # snapshot play temperature (None: trainer default)
    seed: int = 0

    @classmethod
    def from_dict(cls, d: Optional[dict[str, Any]]) -> "LeagueConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown league options: {sorted(unknown)}")
        cfg = cls(**d)
        total = cfg.self_play_ratio + cfg.historical_ratio + cfg.anchor_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"league self_play_ratio + historical_ratio + anchor_ratio must sum to 1, got {total}")
        return cfg


class SnapshotLeague(OpponentProvider):
    """Frozen snapshots of the learner plus anchors, sampled per seat per game."""

    def __init__(self, config: Optional[LeagueConfig] = None, anchors: Optional[Sequence[Agent]] = None) -> None:
        from tabletop_rl.agents.registry import build_agent

        self.config = config or LeagueConfig()
        self.anchors = list(anchors) if anchors is not None else [build_agent(a) for a in self.config.anchors]
        self.snapshots: deque[_Snapshot] = deque()

    @property
    def snapshot_names(self) -> list[str]:
        return [s.name for s in self.snapshots]

    def add_snapshot(self, name: str, agents: list[Agent]) -> None:
        """One frozen agent per policy of the learner (per-seat learners give several)."""
        self.snapshots.append(_Snapshot(name, list(agents)))
        while len(self.snapshots) > max(1, self.config.max_snapshots):
            self.snapshots.popleft()

    def size(self) -> int:
        return sum(len(s.agents) for s in self.snapshots)

    def _pick_snapshot(self, rng: np.random.Generator) -> _Snapshot:
        snaps = list(self.snapshots)
        if not self.config.prioritized:
            return snaps[int(rng.integers(len(snaps)))]
        # Weight by how often each snapshot beats the learner: (1 - learner win rate)^2.
        w = np.asarray([(1.0 - s.wins / s.games) ** 2 + 1e-3 for s in snaps])
        return snaps[int(rng.choice(len(snaps), p=w / w.sum()))]

    def sample_seat(self, seat: int, rng: np.random.Generator) -> Any:
        roll = rng.random()
        c = self.config
        if roll < c.self_play_ratio:
            return LEARNER
        if roll < c.self_play_ratio + c.historical_ratio:
            if self.snapshots:
                snap = self._pick_snapshot(rng)
                a = snap.agents[seat % len(snap.agents)]
                a._snapshot = snap  # type: ignore[attr-defined]
                return a
            return LEARNER
        if self.anchors:
            return self.anchors[int(rng.integers(len(self.anchors)))]
        return LEARNER

    def lineup(self, env, num_players, rng):
        ctrl = [self.sample_seat(s, rng) for s in range(num_players)]
        if all(not isinstance(c, int) for c in ctrl):
            ctrl[int(rng.integers(num_players))] = LEARNER
        return ctrl

    def on_result(self, controllers, returns):
        learner = [s for s, c in enumerate(controllers) if isinstance(c, int)]
        if not learner:
            return
        best = max(returns[s] for s in learner)
        for s, c in enumerate(controllers):
            snap = getattr(c, "_snapshot", None)
            if snap is not None:
                snap.games += 1
                snap.wins += float(best > returns[s]) + 0.5 * float(best == returns[s])
