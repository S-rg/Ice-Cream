"""Replay recording, serialization, and deterministic playback for Ice Cream games."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Optional
import numpy as np

from icecream._core.actions import ActionLayout
from icecream._core.cards import (
    EMPTY,
    NONE_CARD,
    NUM_RANKS,
    UNKNOWN,
    card_to_str,
    card_value,
)
from icecream._core.config import RuleConfig
from icecream._core.engine import Game
from icecream._core.events import PublicEvent
from icecream._core.phases import Phase
from icecream.players import Player


@dataclass
class ReplayFrame:
    """A complete state snapshot at a single step in the game."""

    step: int
    turn: int
    phase: str
    phase_id: int
    current_player: int
    turn_actor: int
    action: Optional[int]
    action_player: Optional[int]
    action_name: Optional[str]
    action_detail: Optional[dict[str, Any]]
    events: list[dict[str, Any]]
    grids: list[list[int]]  # [P, S] full cards in God mode
    known: list[list[list[int]]]  # [Viewer, Owner, Slot]
    peeked_by: list[list[list[bool]]]  # [Owner, Slot, Viewer]
    draw_pile_count: int
    discard: list[int]
    discard_top: int
    drawn: int
    stop_caller: Optional[int]
    turns_left: Optional[int]
    is_terminal: bool
    scores: list[float]  # Actual score for each player
    expected_scores: list[list[float]]  # [Viewer, TargetPlayer]


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer, np.int8, np.int16, np.int32, np.int64)):
        return int(o)
    if isinstance(o, (np.floating, np.float16, np.float32, np.float64)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _event_to_dict(ev: PublicEvent) -> dict[str, Any]:
    return {
        "event_type": str(ev.event_type),
        "player": int(ev.player),
        "target_player": int(ev.target_player) if ev.target_player is not None else None,
        "slot": int(ev.slot) if ev.slot is not None else None,
        "target_slot": int(ev.target_slot) if ev.target_slot is not None else None,
        "rank": int(ev.rank) if ev.rank is not None else None,
        "rank_str": card_to_str(int(ev.rank)) if ev.rank is not None else None,
        "message": str(ev.message),
    }


def _capture_frame(
    game: Game,
    step: int,
    action: Optional[int] = None,
    action_player: Optional[int] = None,
    events: Optional[list[PublicEvent]] = None,
) -> ReplayFrame:
    """Capture a ReplayFrame from current Game state."""
    if game.state is None:
        raise RuntimeError("Game not initialized")
    st = game.state
    n = game.rules.num_players
    s = game.rules.max_slots

    act_name = None
    act_detail = None
    if action is not None:
        try:
            raw_name, raw_detail = game.layout.decode_action(action)
            act_name = str(raw_name)
            act_detail = {
                k: int(v) if isinstance(v, (int, np.integer)) else v
                for k, v in raw_detail.items()
            }
        except Exception:
            act_name = f"ACTION_{action}"
            act_detail = {}

    # Actual scores
    actual_scores: list[float] = []
    for p in range(n):
        total = 0.0
        for slot in range(s):
            c = st.grids[p, slot]
            if c != EMPTY:
                total += float(card_value(c))
        actual_scores.append(total + float(st.penalty_points[p]))

    # Expected scores per viewer perspective
    expected_scores: list[list[float]] = []
    for v in range(n):
        v_scores: list[float] = []
        info = game.infoset(v)
        for target_p in range(n):
            rel_p = (target_p - v) % n
            v_scores.append(round(info.expected_score(rel_p), 2))
        expected_scores.append(v_scores)

    ev_dicts = [_event_to_dict(e) for e in (events or [])]

    return ReplayFrame(
        step=step,
        turn=int(st.turn),
        phase=Phase(st.phase).name,
        phase_id=int(st.phase),
        current_player=int(st.current),
        turn_actor=int(st.turn_actor),
        action=action,
        action_player=action_player,
        action_name=act_name,
        action_detail=act_detail,
        events=ev_dicts,
        grids=[[int(c) for c in st.grids[p]] for p in range(n)],
        known=[
            [[int(st.known[v, p, slot]) for slot in range(s)] for p in range(n)]
            for v in range(n)
        ],
        peeked_by=[
            [[bool(st.peeked_by[p, slot, v]) for v in range(n)] for slot in range(s)]
            for p in range(n)
        ],
        draw_pile_count=len(st.draw_pile),
        discard=[int(c) for c in st.discard],
        discard_top=int(st.discard[-1]) if st.discard else int(NONE_CARD),
        drawn=int(st.drawn),
        stop_caller=int(st.stop_caller) if st.stop_caller is not None else None,
        turns_left=int(st.turns_left) if st.turns_left is not None else None,
        is_terminal=game.is_terminal,
        scores=actual_scores,
        expected_scores=expected_scores,
    )


def reconstruct_frames(
    rules: RuleConfig,
    seed: int,
    actions: list[tuple[int, int]],
) -> list[ReplayFrame]:
    """Deterministically reconstruct all step frames from rules, seed, and actions."""
    game = Game(rules)
    game.reset(seed)

    frames: list[ReplayFrame] = []
    # Step 0: Initial state before any action is taken
    frames.append(_capture_frame(game, step=0, action=None, action_player=None, events=[]))

    for step_idx, (act_player, action) in enumerate(actions, start=1):
        step_res = game.step(action)
        frames.append(
            _capture_frame(
                game,
                step=step_idx,
                action=action,
                action_player=act_player,
                events=step_res.events,
            )
        )

    return frames


@dataclass
class SavedGame:
    """Complete record of a played game suitable for serialization and replay."""

    version: str = "1.0"
    metadata: dict[str, Any] = field(default_factory=dict)
    rules: RuleConfig = field(default_factory=RuleConfig)
    seed: int = 0
    player_names: list[str] = field(default_factory=list)
    actions: list[tuple[int, int]] = field(default_factory=list)
    frames: list[ReplayFrame] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert SavedGame to a JSON-serializable dictionary."""
        return {
            "version": self.version,
            "metadata": self.metadata,
            "rules": {
                "num_players": self.rules.num_players,
                "max_slots": self.rules.max_slots,
                "initial_slots": self.rules.initial_slots,
                "initial_peeks": self.rules.initial_peeks,
                "powers_enabled": self.rules.powers_enabled,
                "matching_enabled": self.rules.matching_enabled,
                "match_self": self.rules.match_self,
                "penalty_enabled": self.rules.penalty_enabled,
                "stop_enabled": self.rules.stop_enabled,
                "max_turns": self.rules.max_turns,
                # Written only off its default, so existing saves are unchanged.
                **({} if self.rules.blind_match else {"blind_match": False}),
                "rule_hash": self.rules.rule_hash(),
            },
            "seed": self.seed,
            "player_names": self.player_names,
            "actions": self.actions,
            "frames": [asdict(f) for f in self.frames],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SavedGame:
        """Create SavedGame from a dictionary, reconstructing frames if missing."""
        rules_dict = data.get("rules", {})
        valid_fields = {
            "num_players",
            "max_slots",
            "initial_slots",
            "initial_peeks",
            "powers_enabled",
            "matching_enabled",
            "match_self",
            "penalty_enabled",
            "stop_enabled",
            "max_turns",
            "blind_match",
        }
        cfg_kwargs = {k: v for k, v in rules_dict.items() if k in valid_fields}
        rules = RuleConfig(**cfg_kwargs)

        seed = int(data.get("seed", 0))
        raw_actions = data.get("actions", [])
        actions: list[tuple[int, int]] = [(int(p), int(a)) for p, a in raw_actions]
        player_names = data.get("player_names", [f"Player {i}" for i in range(rules.num_players)])
        metadata = data.get("metadata", {})
        version = data.get("version", "1.0")

        frames_data = data.get("frames")
        if frames_data:
            frames = [ReplayFrame(**fd) for fd in frames_data]
        else:
            frames = reconstruct_frames(rules, seed, actions)

        return cls(
            version=version,
            metadata=metadata,
            rules=rules,
            seed=seed,
            player_names=player_names,
            actions=actions,
            frames=frames,
        )

    def save(self, filepath: str | Path) -> None:
        """Save to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_default)

    @classmethod
    def load(cls, filepath: str | Path) -> SavedGame:
        """Load from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def save_replay(saved_game: SavedGame, filepath: str | Path) -> None:
    """Save a SavedGame instance to file."""
    saved_game.save(filepath)


def load_replay(filepath: str | Path) -> SavedGame:
    """Load a SavedGame instance from file."""
    return SavedGame.load(filepath)


def record_game(
    players: list[Player],
    rules: RuleConfig | None = None,
    seed: int = 0,
    player_names: list[str] | None = None,
    title: str = "Ice Cream Match",
    max_steps: int = 1000,
) -> SavedGame:
    """Play a complete game between Player instances and return a SavedGame with all frames."""
    if rules is None:
        rules = RuleConfig()
    if len(players) != rules.num_players:
        raise ValueError(f"Expected {rules.num_players} players, got {len(players)}")

    if player_names is None:
        player_names = [f"Player {i} ({type(p).__name__})" for i, p in enumerate(players)]

    for seat, p in enumerate(players):
        p.reset(seat=seat, rules=rules, seed=seed * 100 + seat)

    game = Game(rules)
    game.reset(seed)

    frames: list[ReplayFrame] = []
    actions_taken: list[tuple[int, int]] = []

    # Frame 0
    frames.append(_capture_frame(game, step=0, action=None, action_player=None, events=[]))

    step_count = 0
    while not game.is_terminal and step_count < max_steps:
        seat = game.current_player
        info = game.infoset(seat)
        mask = game.legal_mask()

        action = players[seat].act(info, mask)
        actions_taken.append((seat, action))

        step_res = game.step(action)
        step_count += 1

        for event in step_res.events:
            for p in players:
                p.observe(event)

        frames.append(
            _capture_frame(
                game,
                step=step_count,
                action=action,
                action_player=seat,
                events=step_res.events,
            )
        )

    scores = [float(s) for s in game.returns()]
    from icecream.referee import winning_seats

    winners = winning_seats(scores)
    winner = winners[0]

    metadata = {
        "title": title,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "num_players": rules.num_players,
        "player_names": player_names,
        "winner": winner,
        "winners": winners,
        "winner_name": player_names[winner],
        "scores": scores,
        "total_turns": game.state.turn if game.state else 0,
        "total_steps": step_count,
    }

    return SavedGame(
        version="1.0",
        metadata=metadata,
        rules=rules,
        seed=seed,
        player_names=player_names,
        actions=actions_taken,
        frames=frames,
    )
