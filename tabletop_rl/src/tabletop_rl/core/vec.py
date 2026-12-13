"""Many games stepped side by side, for rollouts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from tabletop_rl.core.game import CHANCE, Game, resolve_chance


@dataclass
class VecStep:
    """What happened in one :meth:`VecGame.step`."""

    done: np.ndarray  # bool[N]: game i ended with this step (and was reset if auto_reset)
    returns: dict[int, np.ndarray] = field(default_factory=dict)  # final returns of games that ended
    lengths: dict[int, int] = field(default_factory=dict)  # decisions in each game that ended


class VecGame:
    """``num_envs`` independent games. Chance nodes are sampled automatically,
    so every game always sits at a decision point (or has just been reset)."""

    def __init__(
        self,
        make_game: Callable[[], Game],
        num_envs: int = 16,
        auto_reset: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.make_game = make_game
        self.num_envs = int(num_envs)
        self.auto_reset = auto_reset
        self.rng = np.random.default_rng(seed)
        self.games = [make_game() for _ in range(self.num_envs)]
        self.spec = self.games[0].spec
        self._len = np.zeros(self.num_envs, dtype=np.int64)
        self.reset()

    def _seed(self) -> int:
        return int(self.rng.integers(0, 2**31 - 1))

    def reset_one(self, i: int, seed: Optional[int] = None) -> None:
        g = self.games[i]
        g.reset(self._seed() if seed is None else int(seed))
        resolve_chance(g, self.rng)
        self._len[i] = 0

    def reset(self, seeds: Optional[np.ndarray] = None) -> None:
        for i in range(self.num_envs):
            self.reset_one(i, None if seeds is None else int(seeds[i]))

    def current_players(self) -> np.ndarray:
        return np.asarray([g.current_player() for g in self.games], dtype=np.int64)

    def legal_masks(self) -> np.ndarray:
        return np.stack([g.legal_mask() for g in self.games])

    def observations(self, players: Optional[np.ndarray] = None) -> list[Any]:
        if players is None:
            players = self.current_players()
        return [g.observation(int(p)) for g, p in zip(self.games, players)]

    def step(self, actions: np.ndarray) -> VecStep:
        out = VecStep(done=np.zeros(self.num_envs, dtype=bool))
        for i, (g, a) in enumerate(zip(self.games, actions)):
            if a < 0:  # this game is not stepped (its seat is waiting)
                continue
            g.step(int(a))
            self._len[i] += 1
            resolve_chance(g, self.rng)
            if g.is_terminal():
                out.done[i] = True
                out.returns[i] = np.asarray(g.returns(), dtype=np.float32)
                out.lengths[i] = int(self._len[i])
                if self.auto_reset:
                    self.reset_one(i)
        return out
