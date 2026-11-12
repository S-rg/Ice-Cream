"""Referee driver: runs a complete game between Player instances."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from icecream._core.config import RuleConfig
from icecream._core.engine import Game
from icecream._core.events import PublicEvent
from icecream.players import Player


def winning_seats(scores) -> list[int]:
    """Every seat sharing the lowest score (more than one on a tie)."""
    best = min(float(s) for s in scores)
    return [i for i, s in enumerate(scores) if float(s) == best]


@dataclass
class GameResult:
    scores: np.ndarray
    winner: int
    turns: int
    num_actions: int
    events: list[PublicEvent]
    actions: list[tuple[int, int]]  # (seat, action)
    rules_hash: str
    rules: RuleConfig | None = None
    seed: int = 0
    # All seats tied for the lowest score. ``winner`` is the first of them,
    # kept for older readers; check ``len(winners) > 1`` for a tie.
    winners: list[int] = field(default_factory=list)

    def to_saved_game(
        self,
        player_names: list[str] | None = None,
        title: str = "Ice Cream Match",
        rules: RuleConfig | None = None,
        seed: int | None = None,
    ):
        """Convert this GameResult into a full SavedGame."""
        from datetime import datetime, timezone
        from icecream.replay import SavedGame, reconstruct_frames

        active_rules = rules if rules is not None else self.rules
        if active_rules is None:
            raise ValueError("rules must be provided either on GameResult or as an argument")
        active_seed = seed if seed is not None else self.seed

        n = active_rules.num_players
        p_names = player_names or [f"Player {i}" for i in range(n)]
        scores_list = [float(s) for s in self.scores]

        frames = reconstruct_frames(active_rules, active_seed, self.actions)

        metadata = {
            "title": title,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seed": active_seed,
            "num_players": n,
            "player_names": p_names,
            "winner": self.winner,
            "winners": list(self.winners) or winning_seats(self.scores),
            "winner_name": p_names[self.winner] if self.winner < len(p_names) else f"Player {self.winner}",
            "scores": scores_list,
            "total_turns": self.turns,
            "total_steps": self.num_actions,
        }

        return SavedGame(
            version="1.0",
            metadata=metadata,
            rules=active_rules,
            seed=active_seed,
            player_names=p_names,
            actions=self.actions,
            frames=frames,
        )


def play_game(
    players: list[Player],
    rules: RuleConfig | None = None,
    seed: int = 0,
    max_steps: int = 1000,
) -> GameResult:
    """Run a single game to completion between Player instances."""
    if rules is None:
        rules = RuleConfig()
    if len(players) != rules.num_players:
        raise ValueError(
            f"Expected {rules.num_players} players, got {len(players)}"
        )

    # Initialize players
    for seat, p in enumerate(players):
        p.reset(seat=seat, rules=rules, seed=seed * 100 + seat)

    game = Game(rules)
    game.reset(seed)

    all_events: list[PublicEvent] = []
    actions_taken: list[tuple[int, int]] = []
    step_count = 0

    while not game.is_terminal and step_count < max_steps:
        seat = game.current_player
        info = game.infoset(seat)
        mask = game.legal_mask()

        action = players[seat].act(info, mask)
        actions_taken.append((seat, action))

        step_res = game.step(action)
        all_events.extend(step_res.events)

        # Broadcast public events to all players
        for event in step_res.events:
            for p in players:
                p.observe(event)

        step_count += 1

    scores = game.returns()
    winners = winning_seats(scores)

    return GameResult(
        scores=scores,
        winner=winners[0],
        winners=winners,
        turns=game.state.turn if game.state else 0,
        num_actions=step_count,
        events=all_events,
        actions=actions_taken,
        rules_hash=rules.rule_hash(),
        rules=rules,
        seed=seed,
    )

