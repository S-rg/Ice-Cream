"""Potential-based reward shaping between a player's consecutive decisions.

``F = weight * (gamma * phi(s') - phi(s))`` where ``s`` and ``s'`` are the same
player's consecutive decision points (``s'`` after all other players' moves in
between) and ``phi = 0`` at the end of the game. Summed over a game the terms
telescope, so shaping speeds up learning without changing which policies are
optimal (Ng, Harada & Russell, 1999). ``phi`` comes from the game's optional
``potential(player)`` method; without it the shaping term is 0.
"""

from __future__ import annotations

from tabletop_rl.rollout.collector import SeatTransition


def shaped_reward(t: SeatTransition, gamma: float = 1.0, weight: float = 0.0, scale: float = 1.0) -> float:
    """The transition's reward (scaled by ``scale``) plus the shaping term."""
    return float(t.reward) * scale + weight * (gamma * float(t.next_phi) - float(t.phi))
