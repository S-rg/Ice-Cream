"""Piles: multi-pile Nim for 2 or more players, with 2-4 random piles dealt at reset. Whoever takes the last
object wins. Observation: Dict{piles: Entities with a pointer action map, me: Box}, so it exercises set
encoders and pointer heads. Action 2*i + k takes k+1 objects from pile i."""

from typing import Optional
import numpy as np
from tabletop_rl.core.game import TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box, Dict, Entities

MAXP = 4


class Piles(Game):
    def __init__(self, num_players: int = 2, max_size: int = 3):
        self.n, self.max_size = num_players, max_size
        self.spec = GameSpec(name="piles", num_players=num_players, num_actions=2 * MAXP,
                             obs_space=Dict({"piles": Entities(MAXP, 2, num_pointer_actions=2),
                                             "me": Box((num_players,))}),
                             perfect_information=True, params={"max_size": max_size})
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        k = int(self.rng.integers(2, MAXP + 1))
        self.piles = [int(x) for x in self.rng.integers(1, self.max_size + 1, size=k)]
        self.player, self.last = 0, None

    def current_player(self):
        return TERMINAL if self.is_terminal() else self.player

    def is_terminal(self):
        return sum(self.piles) == 0

    def legal_mask(self):
        m = np.zeros(2 * MAXP, dtype=bool)
        if self.is_terminal():
            return m
        for i, p in enumerate(self.piles):
            m[2 * i] = p >= 1
            m[2 * i + 1] = p >= 2
        return m

    def step(self, action):
        i, k = divmod(int(action), 2)
        assert self.legal_mask()[action]
        self.piles[i] -= k + 1
        self.last = self.player
        self.player = (self.player + 1) % self.n

    def returns(self):  # whoever takes the last object wins
        r = np.full(self.n, -1.0 / (self.n - 1), dtype=np.float32)
        r[self.last] = 1.0
        return r

    def observation(self, player):
        f = np.zeros((MAXP, 2), np.float32); mask = np.zeros(MAXP, bool); am = np.full((MAXP, 2), -1, np.int64)
        for i, p in enumerate(self.piles):
            f[i] = [p / self.max_size, 1.0]; mask[i] = True; am[i] = [2 * i, 2 * i + 1]
        me = np.zeros(self.n, np.float32); me[(player - self.player) % self.n] = 1.0
        return {"piles": {"features": f, "mask": mask, "action_map": am}, "me": me}

    def clone(self):
        g = Piles.__new__(Piles); g.__dict__ = {**self.__dict__, "piles": list(self.piles),
                                                 "rng": np.random.default_rng(int(self.rng.integers(2**31)))}
        return g

    def infostate_key(self, player):
        return f"{player}:{self.player}:{','.join(map(str, self.piles))}"
