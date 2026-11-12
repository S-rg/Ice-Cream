"""Frozen RuleConfig dataclass governing game variants."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json


@dataclass(frozen=True)
class RuleConfig:
    num_players: int = 2
    max_slots: int = 4
    initial_slots: int = 4
    initial_peeks: int = 2
    powers_enabled: bool = True
    matching_enabled: bool = True
    match_self: bool = True
    penalty_enabled: bool = True
    stop_enabled: bool = True
    max_turns: int = 100
    # False: a seat may only match cards it knows equal the discard, and seats
    # that know none are skipped instead of being asked to pass.
    blind_match: bool = True

    def __post_init__(self) -> None:
        if not (2 <= self.num_players <= 4):
            raise ValueError(f"num_players must be between 2 and 4, got {self.num_players}")
        if self.initial_slots > self.max_slots:
            raise ValueError(
                f"initial_slots ({self.initial_slots}) cannot exceed max_slots ({self.max_slots})"
            )
        if self.penalty_enabled and self.max_slots <= self.initial_slots:
            # If penalty enabled, max_slots should ideally be > initial_slots (e.g. 6)
            pass

    def rule_hash(self) -> str:
        """Deterministic 8-character hex hash identifying this ruleset."""
        data = {
            "num_players": self.num_players,
            "max_slots": self.max_slots,
            "initial_slots": self.initial_slots,
            "initial_peeks": self.initial_peeks,
            "powers_enabled": self.powers_enabled,
            "matching_enabled": self.matching_enabled,
            "match_self": self.match_self,
            "penalty_enabled": self.penalty_enabled,
            "stop_enabled": self.stop_enabled,
            "max_turns": self.max_turns,
        }
        if not self.blind_match:  # absent at the default so older hashes still match
            data["blind_match"] = False
        serialized = json.dumps(data, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]

    def hash(self) -> str:
        """Alias for rule_hash() as described in architecture specification."""
        return self.rule_hash()
