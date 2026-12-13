"""Kuhn poker for 2+ players: a tiny hidden-information game with known equilibria.

Rules (as in OpenSpiel's ``kuhn_poker``): a deck of ``num_players + 1`` cards;
everyone antes 1 and is dealt one card (chance nodes). Players act in turn with
two actions, ``0 = pass`` and ``1 = bet``. Until someone bets, ``pass`` checks;
after a bet, every other player gets one decision: ``bet`` calls, ``pass``
folds. The highest card among players still in wins the pot. For two players
the game value for player 0 is ``-1/18``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from tabletop_rl.core.game import CHANCE, TERMINAL, Game, GameSpec
from tabletop_rl.core.registry import register_game
from tabletop_rl.core.spaces import Box

PASS, BET = 0, 1


@register_game("kuhn_poker")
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
