"""Reward calculation and potential-based reward shaping."""

from __future__ import annotations

import numpy as np
from icecream import InfoSet


def compute_final_reward(scores: np.ndarray, seat: int, scale: float = 10.0) -> float:
    """Calculate terminal reward: (mean(other_scores) - my_score) / scale."""
    p_count = len(scores)
    my_score = scores[seat]
    other_scores = [scores[o] for o in range(p_count) if o != seat]
    mean_other = float(np.mean(other_scores)) if other_scores else 0.0
    return float(mean_other - my_score) / scale


def compute_potential(info: InfoSet) -> float:
    """Potential function Phi(s) = E[opp score | my knowledge] - E[my score | my knowledge]."""
    p_count = info.num_players
    my_exp = info.expected_score(0)
    other_exps = [info.expected_score(o) for o in range(1, p_count)]
    mean_other = float(np.mean(other_exps)) if other_exps else 0.0
    return float(mean_other - my_exp)


def compute_shaped_reward(
    prev_info: InfoSet,
    curr_info: InfoSet,
    gamma: float = 1.0,
    weight: float = 0.1,
) -> float:
    """Potential-based reward shaping: gamma * Phi(s') - Phi(s).

    For the terms to telescope (so shaping cannot change the optimal policy),
    ``prev_info`` and ``curr_info`` must be the same seat's *consecutive
    decision points*: ``s'`` is where the seat next decides, after every other
    seat's moves in between, not the position right after its own move. The
    seat's last decision of a game uses :func:`compute_terminal_shaping`.
    """
    phi_prev = compute_potential(prev_info)
    phi_curr = compute_potential(curr_info)
    return float(weight * (gamma * phi_curr - phi_prev))


def compute_terminal_shaping(prev_info: InfoSet, weight: float = 0.1) -> float:
    """Shaping for a seat's last decision of a game: gamma * Phi(terminal) - Phi(s).

    The potential of a terminal state is 0, so this is ``-weight * Phi(s)``.
    Added to the final reward, it closes the telescoping sum over the game.
    """
    return float(-weight * compute_potential(prev_info))
