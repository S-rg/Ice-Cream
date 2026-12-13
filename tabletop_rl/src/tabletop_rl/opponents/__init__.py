"""Opponents during training: self-play, fixed agents, snapshot leagues and population leagues."""

from tabletop_rl.opponents.provider import (
    LEARNER,
    FixedOpponents,
    LeagueConfig,
    OpponentProvider,
    SelfPlay,
    SnapshotLeague,
)

__all__ = ["LEARNER", "OpponentProvider", "SelfPlay", "FixedOpponents", "SnapshotLeague", "LeagueConfig"]
