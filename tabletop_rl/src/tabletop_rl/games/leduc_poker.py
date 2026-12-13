"""Leduc poker (two players): hidden information, chance, two betting rounds.

Six cards: two each of three ranks. Both players ante 1 and get one private
card. Round 1 bets are 2, round 2 bets are 4, with at most two raises per
round. After round 1 a public card is dealt. A private card that pairs the
public card wins, otherwise the higher rank; equal ranks split the pot.

Actions: ``0 = fold`` (only when facing a bet), ``1 = call/check``, ``2 = raise``.
Deals are explicit chance nodes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from tabletop_rl.core.game import CHANCE, TERMINAL, Game, GameSpec
from tabletop_rl.core.registry import register_game
from tabletop_rl.core.spaces import Box

FOLD, CALL, RAISE = 0, 1, 2
RANKS = 3
MAX_RAISES = 2
MAX_ROUND_ACTIONS = 2 * MAX_RAISES  # e.g. call, raise, raise, call


@register_game("leduc_poker")
class LeducPoker(Game):
    def __init__(self) -> None:
        hist = 2 * MAX_ROUND_ACTIONS * 3
        obs_dim = 2 + RANKS + (RANKS + 1) + 2 + hist + 2
        self.spec = GameSpec(
            name="leduc_poker",
            num_players=2,
            num_actions=3,
            obs_space=Box((obs_dim,)),
            privileged_space=Box((2 * RANKS + (RANKS + 1) + 2 + hist + 2,)),
            perfect_information=False,
            max_game_length=2 * MAX_ROUND_ACTIONS,
        )
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        self.private: list[int] = []  # card ids 0..5, rank = id // 2
        self.public: Optional[int] = None
        self.round = 0
        self.rounds: list[list[int]] = [[], []]
        self.contrib = np.ones(2, dtype=np.float32)
        self.raises = 0
        self.player = 0
        self.folded: Optional[int] = None
        self.done = False

    # ------------------------------------------------------------ chance

    def _need_chance(self) -> bool:
        return len(self.private) < 2 or (self.round == 1 and self.public is None)

    def current_player(self) -> int:
        if self.done:
            return TERMINAL
        if self._need_chance():
            return CHANCE
        return self.player

    def is_terminal(self) -> bool:
        return self.done

    def _dealt(self) -> list[int]:
        return self.private + ([self.public] if self.public is not None else [])

    def chance_outcomes(self) -> list[tuple[int, float]]:
        left = [c for c in range(6) if c not in self._dealt()]
        return [(c, 1.0 / len(left)) for c in left]

    def apply_chance(self, outcome: int) -> None:
        if outcome in self._dealt():
            raise ValueError("card already dealt")
        if len(self.private) < 2:
            self.private.append(int(outcome))
        else:
            self.public = int(outcome)

    # ------------------------------------------------------------ play

    def _bet_size(self) -> float:
        return 2.0 if self.round == 0 else 4.0

    def _facing_bet(self) -> bool:
        return self.contrib[self.player] < self.contrib[1 - self.player]

    def legal_mask(self) -> np.ndarray:
        m = np.zeros(3, dtype=bool)
        if self.current_player() < 0:
            return m
        m[CALL] = True
        m[FOLD] = self._facing_bet()
        m[RAISE] = self.raises < MAX_RAISES
        return m

    def step(self, action: int) -> None:
        a = int(action)
        if not self.legal_mask()[a]:
            raise ValueError(f"Illegal action {a}")
        p = self.player
        hist = self.rounds[self.round]
        hist.append(a)
        if a == FOLD:
            self.folded = p
            self.done = True
            return
        if a == RAISE:
            self.contrib[p] = self.contrib[1 - p] + self._bet_size()
            self.raises += 1
            self.player = 1 - p
            return
        # call / check
        self.contrib[p] = self.contrib[1 - p]
        if len(hist) >= 2:  # check-check, or a call of a raise
            if self.round == 0:
                self.round = 1
                self.raises = 0
                self.player = 0
            else:
                self.done = True
        else:
            self.player = 1 - p

    def _rank(self, card: int) -> int:
        return card // 2

    def returns(self) -> np.ndarray:
        if not self.done:
            return np.zeros(2, dtype=np.float32)
        pot = float(self.contrib.sum())
        if self.folded is not None:
            winner = 1 - self.folded
            r = -self.contrib.copy()
            r[winner] += pot
            return r
        pub = self._rank(self.public)
        score = [
            (10 + self._rank(c)) if self._rank(c) == pub else self._rank(c) for c in self.private
        ]
        r = -self.contrib.copy()
        if score[0] == score[1]:
            r += pot / 2
        else:
            r[int(score[1] > score[0])] += pot
        return r.astype(np.float32)

    # ------------------------------------------------------------ views

    def _public_part(self) -> np.ndarray:
        pub = np.zeros(RANKS + 1, dtype=np.float32)
        if self.public is None:
            pub[RANKS] = 1.0
        else:
            pub[self._rank(self.public)] = 1.0
        rnd = np.zeros(2, dtype=np.float32)
        rnd[self.round] = 1.0
        hist = np.zeros((2, MAX_ROUND_ACTIONS, 3), dtype=np.float32)
        for r, acts in enumerate(self.rounds):
            for i, a in enumerate(acts[:MAX_ROUND_ACTIONS]):
                hist[r, i, a] = 1.0
        pot = self.contrib / 13.0
        return np.concatenate([pub, rnd, hist.reshape(-1), pot])

    def observation(self, player: int) -> np.ndarray:
        pos = np.zeros(2, dtype=np.float32)
        pos[player] = 1.0
        card = np.zeros(RANKS, dtype=np.float32)
        if len(self.private) > player:
            card[self._rank(self.private[player])] = 1.0
        return np.concatenate([pos, card, self._public_part()])

    def state_observation(self) -> np.ndarray:
        cards = np.zeros((2, RANKS), dtype=np.float32)
        for p, c in enumerate(self.private):
            cards[p, self._rank(c)] = 1.0
        return np.concatenate([cards.reshape(-1), self._public_part()])

    def infostate_key(self, player: int) -> str:
        card = self._rank(self.private[player]) if len(self.private) > player else "?"
        pub = "?" if self.public is None else self._rank(self.public)
        hist = "/".join("".join("fcr"[a] for a in acts) for acts in self.rounds)
        return f"{player}:{card}:{pub}:{hist}"

    def observation_text(self, player: int) -> str:
        names = "JQK"
        card = names[self._rank(self.private[player])] if len(self.private) > player else "?"
        pub = "none yet" if self.public is None else names[self._rank(self.public)]
        hist = " | ".join(" ".join(["fold", "call", "raise"][a] for a in acts) for acts in self.rounds)
        return (f"Leduc poker. You are player {player} holding {card}; public card: {pub}. "
                f"Betting: {hist or '(none)'}. Pot contributions: {self.contrib.tolist()}. "
                "Actions: 0=fold, 1=call/check, 2=raise.")

    def action_name(self, action: int) -> str:
        return ["fold", "call", "raise"][int(action)]

    def clone(self) -> "LeducPoker":
        g = object.__new__(LeducPoker)
        g.__dict__.update(self.__dict__)
        g.private = list(self.private)
        g.rounds = [list(r) for r in self.rounds]
        g.contrib = self.contrib.copy()
        return g

    def determinize(self, player: int, rng: np.random.Generator) -> "LeducPoker":
        g = self.clone()
        if len(g.private) < 2:
            return g
        seen = {g.private[player]} | ({g.public} if g.public is not None else set())
        pool = [c for c in range(6) if c not in seen]
        g.private[1 - player] = int(rng.choice(pool))
        return g
