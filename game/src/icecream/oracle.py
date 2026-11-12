"""Privileged ground truth access for training critics and auxiliary belief targets only."""

from __future__ import annotations

from typing import Any
import numpy as np
from icecream._core.engine import Game


def privileged_state(game: Game) -> dict[str, Any]:
    """Extract full ground-truth state from a Game.

    IMPORTANT: This function is exclusively for RL critics, auxiliary loss targets,
    and simulation debugging. It must NEVER be called by game-playing agents.
    """
    if game.state is None:
        raise RuntimeError("Game not initialized")
    st = game.state
    return {
        "grids": st.grids.copy(),
        "known": st.known.copy(),
        "peeked_by": st.peeked_by.copy(),
        "draw_pile": list(st.draw_pile),
        "discard": list(st.discard),
        "discard_counts": st.discard_counts.copy(),
        "penalty_points": st.penalty_points.copy(),
        "phase": st.phase,
        "current": st.current,
        "turn_actor": st.turn_actor,
        "drawn": st.drawn,
        "pending": st.pending,
        "stop_caller": st.stop_caller,
        "turn": st.turn,
        "turns_left": st.turns_left,
    }
