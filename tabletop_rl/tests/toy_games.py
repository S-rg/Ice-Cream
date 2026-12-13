"""Small games for the library's own tests, so tabletop-rl tests without any game package installed.

Copies of tic-tac-toe, n-player Kuhn poker, Piles (Nim with an Entities observation) and Remember (a memory
test) from the repository's games/ folder. Tests name them as ``toy_games:TicTacToe`` and so on, which also
works in spawned worker processes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from tabletop_rl.core.game import CHANCE, TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box, Dict, Entities

class BoardGame(Game):
    """Two players on a ``rows x cols`` grid; player 0 moves first."""

    rows: int
    cols: int
    name: str

    def __init__(self) -> None:
        self.spec = GameSpec(
            name=self.name,
            num_players=2,
            num_actions=self._num_actions(),
            obs_space=Box((3, self.rows, self.cols)),
            privileged_space=Box((3 * self.rows * self.cols,)),
            perfect_information=True,
            max_game_length=self.rows * self.cols,
        )
        self.reset()

    def _num_actions(self) -> int:
        raise NotImplementedError

    def reset(self, seed: Optional[int] = None) -> None:
        self.board = np.full((self.rows, self.cols), -1, dtype=np.int8)
        self.player = 0
        self.winner: Optional[int] = None
        self.moves = 0
        self.history: list[int] = []

    def current_player(self) -> int:
        return TERMINAL if self.is_terminal() else self.player

    def is_terminal(self) -> bool:
        return self.winner is not None or self.moves == self.rows * self.cols

    def returns(self) -> np.ndarray:
        if self.winner is None:
            return np.zeros(2, dtype=np.float32)
        r = np.full(2, -1.0, dtype=np.float32)
        r[self.winner] = 1.0
        return r

    def observation(self, player: int) -> np.ndarray:
        """Planes: the observer's stones, the opponent's, and 'observer to move'."""
        obs = np.zeros((3, self.rows, self.cols), dtype=np.float32)
        obs[0] = self.board == player
        obs[1] = self.board == 1 - player
        obs[2] = float(self.player == player)
        return obs

    def state_observation(self) -> np.ndarray:
        return self.observation(0).reshape(-1)

    def clone(self) -> "BoardGame":
        g = object.__new__(type(self))
        g.__dict__.update(self.__dict__)
        g.board = self.board.copy()
        g.history = list(self.history)
        return g

    def determinize(self, player: int, rng: np.random.Generator) -> "BoardGame":
        return self.clone()  # perfect information

    def infostate_key(self, player: int) -> str:
        return f"{self.player}:" + ",".join(map(str, self.history))

    def observation_text(self, player: int) -> str:
        sym = {-1: ".", 0: "X", 1: "O"}
        rows = ["".join(sym[int(v)] for v in row) for row in self.board]
        return f"You are {'XO'[player]}.\n" + "\n".join(rows)

    def _check_win(self, r: int, c: int) -> bool:
        p = self.board[r, c]
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for sgn in (1, -1):
                rr, cc = r + sgn * dr, c + sgn * dc
                while 0 <= rr < self.rows and 0 <= cc < self.cols and self.board[rr, cc] == p:
                    n += 1
                    rr += sgn * dr
                    cc += sgn * dc
            if n >= self.win_length:
                return True
        return False


class TicTacToe(BoardGame):
    rows = cols = 3
    win_length = 3
    name = "tictactoe"

    def _num_actions(self) -> int:
        return 9

    def legal_mask(self) -> np.ndarray:
        if self.is_terminal():
            return np.zeros(9, dtype=bool)
        return (self.board.reshape(-1) == -1)

    def step(self, action: int) -> None:
        r, c = divmod(int(action), 3)
        if self.board[r, c] != -1 or self.is_terminal():
            raise ValueError(f"Illegal move {action}")
        self.board[r, c] = self.player
        self.moves += 1
        self.history.append(int(action))
        if self._check_win(r, c):
            self.winner = self.player
        self.player = 1 - self.player


PASS, BET = 0, 1


class KuhnPoker(Game):
    def __init__(self, num_players: int = 2) -> None:
        if num_players < 2:
            raise ValueError("Kuhn poker needs at least 2 players")
        n = int(num_players)
        self.n = n
        self.deck_size = n + 1
        self.max_actions = 2 * n - 1
        obs_dim = n + self.deck_size + self.max_actions * 2
        self.spec = GameSpec(
            name="kuhn_poker",
            num_players=n,
            num_actions=2,
            obs_space=Box((obs_dim,)),
            privileged_space=Box((n * self.deck_size + self.max_actions * 2,)),
            perfect_information=False,
            max_game_length=self.max_actions,
            params={"num_players": n},
        )
        self.reset()

    # ------------------------------------------------------------ state

    def reset(self, seed: Optional[int] = None) -> None:
        self.cards: list[int] = []
        self.history: list[int] = []
        self.bettor: Optional[int] = None

    def _acting_order_done(self) -> bool:
        h = self.history
        if self.bettor is None:
            return len(h) == self.n
        return len(h) == self.bettor + self.n  # bettor's index + one decision for each other player

    def current_player(self) -> int:
        if len(self.cards) < self.n:
            return CHANCE
        if self._acting_order_done():
            return TERMINAL
        return len(self.history) % self.n

    def is_terminal(self) -> bool:
        return len(self.cards) == self.n and self._acting_order_done()

    def chance_outcomes(self) -> list[tuple[int, float]]:
        left = [c for c in range(self.deck_size) if c not in self.cards]
        return [(c, 1.0 / len(left)) for c in left]

    def apply_chance(self, outcome: int) -> None:
        if outcome in self.cards:
            raise ValueError("card already dealt")
        self.cards.append(int(outcome))

    def legal_mask(self) -> np.ndarray:
        p = self.current_player()
        return np.array([True, True]) if p >= 0 else np.zeros(2, dtype=bool)

    def step(self, action: int) -> None:
        if self.current_player() < 0:
            raise ValueError("not a decision node")
        if self.bettor is None and action == BET:
            self.bettor = len(self.history)
        self.history.append(int(action))

    def _contributions(self) -> np.ndarray:
        c = np.ones(self.n, dtype=np.float32)
        if self.bettor is not None:
            for i, a in enumerate(self.history):
                if i >= self.bettor and a == BET:
                    c[i % self.n] += 1
        return c

    def _in_hand(self) -> list[int]:
        if self.bettor is None:
            return list(range(self.n))
        return sorted({i % self.n for i, a in enumerate(self.history) if i >= self.bettor and a == BET})

    def returns(self) -> np.ndarray:
        if not self.is_terminal():
            return np.zeros(self.n, dtype=np.float32)
        contrib = self._contributions()
        live = self._in_hand()
        winner = max(live, key=lambda p: self.cards[p])
        r = -contrib
        r[winner] += contrib.sum()
        return r.astype(np.float32)

    # ------------------------------------------------------------ views

    def _history_planes(self) -> np.ndarray:
        h = np.zeros((self.max_actions, 2), dtype=np.float32)
        for i, a in enumerate(self.history):
            h[i, a] = 1.0
        return h.reshape(-1)

    def observation(self, player: int) -> np.ndarray:
        pos = np.zeros(self.n, dtype=np.float32)
        pos[player] = 1.0
        card = np.zeros(self.deck_size, dtype=np.float32)
        if len(self.cards) > player:
            card[self.cards[player]] = 1.0
        return np.concatenate([pos, card, self._history_planes()])

    def state_observation(self) -> np.ndarray:
        cards = np.zeros((self.n, self.deck_size), dtype=np.float32)
        for p, c in enumerate(self.cards):
            cards[p, c] = 1.0
        return np.concatenate([cards.reshape(-1), self._history_planes()])

    def infostate_key(self, player: int) -> str:
        card = self.cards[player] if len(self.cards) > player else "?"
        return f"{card}|" + "".join("pb"[a] for a in self.history)

    def observation_text(self, player: int) -> str:
        card = self.cards[player] if len(self.cards) > player else None
        hist = " ".join(["pass", "bet"][a] for a in self.history) or "(none)"
        return f"Kuhn poker, {self.n} players, you are player {player} holding card {card} (higher wins). Actions so far: {hist}. Actions: 0=pass/fold, 1=bet/call."

    def action_name(self, action: int) -> str:
        return ["pass", "bet"][int(action)]

    def clone(self) -> "KuhnPoker":
        g = object.__new__(KuhnPoker)
        g.__dict__.update(self.__dict__)
        g.cards = list(self.cards)
        g.history = list(self.history)
        return g

    def determinize(self, player: int, rng: np.random.Generator) -> "KuhnPoker":
        """Other players' cards redrawn uniformly from the cards ``player`` has not seen."""
        g = self.clone()
        if len(g.cards) <= player:
            return g
        others = [p for p in range(len(g.cards)) if p != player]
        pool = [c for c in range(self.deck_size) if c != g.cards[player]]
        pick = rng.permutation(pool)[: len(others)]
        for p, c in zip(others, pick):
            g.cards[p] = int(c)
        return g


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
