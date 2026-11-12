"""Public events recorded during a game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PublicEvent:
    event_type: str
    player: int
    target_player: Optional[int] = None
    slot: Optional[int] = None
    target_slot: Optional[int] = None
    rank: Optional[int] = None
    message: str = ""

    def __repr__(self) -> str:
        parts = [f"type={self.event_type}", f"p={self.player}"]
        if self.target_player is not None:
            parts.append(f"target_p={self.target_player}")
        if self.slot is not None:
            parts.append(f"slot={self.slot}")
        if self.target_slot is not None:
            parts.append(f"target_slot={self.target_slot}")
        if self.rank is not None:
            parts.append(f"rank={self.rank}")
        if self.message:
            parts.append(f"msg='{self.message}'")
        return f"PublicEvent({', '.join(parts)})"
