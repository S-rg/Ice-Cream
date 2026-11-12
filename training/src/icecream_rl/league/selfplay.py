"""Snapshot league: train against frozen past versions of the learners.

Every ``snapshot_every`` environment steps the training pipeline freezes a copy
of the current policies and adds it to a :class:`LeaguePool`, which also holds
the heuristic and random anchors. When a training game starts, each seat that
could be played by the learner is instead given, with the configured
probabilities, to a past snapshot or an anchor (via :class:`LeagueMatchmaker`).

Playing only the current versions of the other learners lets a group of
policies drift into a narrow style that beats each other but not much else.
Mixing in past versions keeps old strategies in the opponent population, so a
policy that forgets how to beat them is penalised.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

from icecream_rl.agents.base import Agent
from icecream_rl.league.matchmaking import LeagueMatchmaker
from icecream_rl.league.pool import LeaguePool


class _Self:
    """Sentinel the matchmaker returns when the learner itself should play."""


SELF = _Self()


@dataclass
class LeagueConfig:
    """The ``league:`` block of an experiment config."""

    snapshot_every: int = 200_000
    max_snapshots: int = 10
    self_play_ratio: float = 0.5
    historical_ratio: float = 0.3
    anchor_ratio: float = 0.2
    temperature: Optional[float] = None  # None: the trainer's eval_temperature
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LeagueConfig":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        unknown = set(d or {}) - set(known)
        if unknown:
            raise ValueError(f"Unknown league options: {sorted(unknown)}")
        cfg = cls(**known)
        total = cfg.self_play_ratio + cfg.historical_ratio + cfg.anchor_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                "league self_play_ratio + historical_ratio + anchor_ratio must sum "
                f"to 1, got {total}"
            )
        return cfg


class SnapshotLeague:
    """A pool of frozen snapshots plus anchors, sampled per seat per game."""

    def __init__(self, config: Optional[LeagueConfig] = None) -> None:
        self.config = config or LeagueConfig()
        self.pool = LeaguePool()
        self.matchmaker = LeagueMatchmaker(
            self.pool,
            self_play_ratio=self.config.self_play_ratio,
            historical_ratio=self.config.historical_ratio,
            anchor_ratio=self.config.anchor_ratio,
            seed=self.config.seed,
            empty_history="self",
        )
        self._snapshots: deque[tuple[str, list[str]]] = deque()

    @property
    def snapshot_names(self) -> list[str]:
        return [name for name, _ in self._snapshots]

    def add_snapshot(self, name: str, agents: list[Agent]) -> None:
        """Add one frozen agent per policy under ``name``, evicting the oldest snapshot."""
        ids = []
        for k, agent in enumerate(agents):
            agent_id = f"{name}/p{k}"
            self.pool.add_agent(agent_id, agent)
            ids.append(agent_id)
        self._snapshots.append((name, ids))
        while len(self._snapshots) > max(1, self.config.max_snapshots):
            _, old = self._snapshots.popleft()
            for agent_id in old:
                self.pool.entries.pop(agent_id, None)

    def sample_opponent(self) -> Optional[Agent]:
        """An opponent agent for one seat of one game, or None for the learner itself."""
        a = self.matchmaker.sample_opponent(SELF)  # type: ignore[arg-type]
        return None if a is SELF else a

    def size(self) -> int:
        return sum(len(ids) for _, ids in self._snapshots)
