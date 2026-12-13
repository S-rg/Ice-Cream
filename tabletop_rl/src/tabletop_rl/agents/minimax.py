"""``minimax``: depth-limited negamax with alpha-beta for two-player, zero-sum,
perfect-information games (needs ``clone``). With no depth limit on a small game
(tic-tac-toe) it plays perfectly; ties between equally good moves are broken at
random, so it is a varied but never-losing opponent.

Explicit chance nodes are handled by expectation (expectiminimax, no pruning
below them). Leaves cut off by ``depth`` score 0 unless the game offers
``potential(player)``, which is then used as the heuristic.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from tabletop_rl.agents.base import Agent, AgentCaps, DecisionContext
from tabletop_rl.agents.registry import register_agent
from tabletop_rl.core.game import CHANCE, Game, capabilities_of


@register_agent("minimax")
class MinimaxAgent(Agent):
    caps = AgentCaps(stochastic=True, needs_game=True)

    def __init__(self, depth: Optional[int] = None, max_nodes: int = 2_000_000) -> None:
        self.depth = None if depth in (None, 0, "none") else int(depth)
        self.max_nodes = int(max_nodes)
        self.name = "minimax" if self.depth is None else f"minimax:depth={self.depth}"
        self._cache: dict[Any, float] = {}

    def reset(self, player, spec, seed):
        super().reset(player, spec, seed)
        if spec.num_players != 2 or not spec.perfect_information:
            raise ValueError("minimax is for two-player perfect-information games")

    def _key(self, g: Game) -> Any:
        """A transposition key: in a perfect-information game the mover's observation
        identifies the position, whatever move order reached it."""
        cp = g.current_player()
        obs = g.observation(cp)
        if isinstance(obs, np.ndarray):
            return cp, obs.shape, obs.tobytes()
        return (cp, g.infostate_key(0)) if "infostate_key" in self._caps else None

    def _value(self, g: Game, player: int, depth: Optional[int], alpha: float, beta: float) -> float:
        """Value of ``g`` for ``player``. Exact searches (no depth) are memoised and
        unpruned; depth-limited ones use alpha-beta."""
        self._nodes += 1
        if self._nodes > self.max_nodes:
            raise RuntimeError(f"minimax searched more than {self.max_nodes:,} nodes; set a depth")
        if g.is_terminal():
            return float(g.returns()[player])
        cp = g.current_player()
        if cp == CHANCE:
            v = 0.0
            for outcome, prob in g.chance_outcomes():
                c = g.clone()
                c.apply_chance(outcome)
                v += prob * self._value(c, player, depth, -np.inf, np.inf)
            return v
        if depth is not None and depth <= 0:
            return float(g.potential(player)) if "potential" in self._caps else 0.0
        key = self._key(g) if depth is None else None
        if key is not None and (key, player) in self._cache:
            return self._cache[key, player]
        maximise = cp == player
        best = -np.inf if maximise else np.inf
        for a in np.flatnonzero(g.legal_mask()):
            c = g.clone()
            c.step(int(a))
            v = self._value(c, player, None if depth is None else depth - 1, alpha, beta)
            if maximise:
                best = max(best, v)
                alpha = max(alpha, v)
            else:
                best = min(best, v)
                beta = min(beta, v)
            if depth is not None and alpha >= beta:
                break
        if key is not None:
            self._cache[key, player] = best
        return best

    def action_values(self, game: Game, player: int) -> dict[int, float]:
        self._nodes = 0
        self._caps = capabilities_of(game)
        out = {}
        for a in np.flatnonzero(game.legal_mask()):
            c = game.clone()
            c.step(int(a))
            out[int(a)] = self._value(c, player, None if self.depth is None else self.depth - 1, -np.inf, np.inf)
        return out

    def act(self, obs: Any, mask: np.ndarray, ctx: DecisionContext) -> int:
        if ctx.game is None:
            raise ValueError("minimax needs the live game (ctx.game)")
        vals = self.action_values(ctx.game, ctx.player)
        best = max(vals.values())
        choices = [a for a, v in vals.items() if v >= best - 1e-9]
        return int(ctx.rng.choice(choices))
