"""Remember: a one-player memory test. a bit is shown on the first move only and must be repeated
``delay`` moves later. Without memory the best possible return is 0 (a coin flip)."""
from typing import Optional

import numpy as np

from tabletop_rl.core.game import TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box


class Remember(Game):
    def __init__(self, delay: int = 3):
        self.delay = delay
        self.spec = GameSpec(name="remember", num_players=1, num_actions=2, obs_space=Box((3,)),
                             params={"delay": delay})
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.bit, self.t, self.answer = int(self.rng.integers(2)), 0, None

    def current_player(self):
        return TERMINAL if self.is_terminal() else 0

    def is_terminal(self):
        return self.answer is not None

    def legal_mask(self):
        return np.ones(2, bool) if not self.is_terminal() else np.zeros(2, bool)

    def step(self, action):
        if self.t == self.delay:
            self.answer = int(action)
        self.t += 1

    def returns(self):
        return np.array([1.0 if self.answer == self.bit else -1.0], np.float32)

    def observation(self, player):
        o = np.zeros(3, np.float32)
        if self.t == 0:
            o[self.bit] = 1.0
        o[2] = float(self.t == self.delay)  # "answer now"
        return o
