"""Splendor: an engine-building card game for 2 to 4 players.

Rules
-----
The bank holds gem tokens in five colours (4 each with 2 players, 5 with 3, 7 with 4) and 5 gold wildcards.
Cards come in three tiers, each a shuffled deck with four cards face up. A card costs gems, gives a permanent
one-gem discount in its colour (its *bonus*) and may score points. ``num_players + 1`` nobles are on offer;
a noble joins the first player whose bonuses meet its needs and scores 3 points.

On your turn, do one of:

- take 3 gems of different colours (2 or 1 if fewer colours are left in the bank);
- take 2 gems of one colour, if the bank has at least 4 of it;
- reserve a face-up card or the top card of a deck (at most 3 reserved) and take a gold if any is left;
  a card reserved from a deck is hidden from the other players;
- buy a face-up card or one of your reserved cards. Bonuses lower the price; gold covers any shortfall.
  Coloured gems are spent before gold.

If you have no move you pass. Ending a turn with more than 10 tokens, you discard down to 10, one token per
action. Then, if your bonuses meet one or more nobles' needs, one joins you (you choose if several do).

When a player reaches 15 points, the round is finished so that everyone has had the same number of turns.
The most points wins; ties go to fewer purchased cards, and players still tied share the win. A game that
reaches ``max_rounds`` rounds without a winner is a draw.

Returns are zero-sum. With ``reward="win"`` (the default) one winner gets 1 and every other player
``-1 / (num_players - 1)``; players sharing the win share its value. With ``reward="rank_points"`` each player
gets ``rank_weight`` times a score for its finishing place (1 for first down to -1 for last, evenly spaced,
averaged over tied places) plus ``1 - rank_weight`` times its points above the table's mean, over
``win_points``. Places are ordered as the winner is: points, then fewer purchased cards. With the default
``rank_weight=0.75`` a better place always outweighs any points margin (one place is worth 0.5, and no points
margin reaches 0.5 / 0.25 * 15 = 30 points), so the winner still has the highest return; points only reward
finishing well within a place. A game without a winner (``max_rounds`` reached) is 0 for everyone either way.

Actions (72)
------------
====== ===========================================================
0-9    take 3 different gems (``TAKE3_COMBOS``)
10-19  take 2 different gems (``TAKE2_COMBOS``), only if 2 colours are left
20-24  take 1 gem, only if 1 colour is left
25-29  take 2 gems of one colour
30-41  reserve face-up card ``tier * 4 + slot``
42-44  reserve the top card of deck ``tier``
45-56  buy face-up card ``tier * 4 + slot``
57-59  buy reserved card 0, 1, 2
60     pass (only when nothing else is legal)
61-66  discard a token (5 colours, then gold)
67-71  choose noble slot 0-4
====== ===========================================================
"""

from __future__ import annotations

from array import array
from itertools import combinations
from typing import Optional, Sequence

import numpy as np

from tabletop_rl.core.game import TERMINAL, Game, GameSpec
from tabletop_rl.core.spaces import Box
from tabletop_games.splendor.cards import CARDS, GOLD, NOBLES, SHORT, TOKEN_NAMES, Card, Noble

TAKE3_COMBOS = list(combinations(range(5), 3))
TAKE2_COMBOS = list(combinations(range(5), 2))
_TAKE3_BITS = [sum(1 << k for k in combo) for combo in TAKE3_COMBOS]  # each combo as a bitmask of colours

TAKE3 = 0
TAKE2 = 10
TAKE1 = 20
TAKE_DOUBLE = 25
RESERVE_BOARD = 30
RESERVE_DECK = 42
BUY_BOARD = 45
BUY_RESERVED = 57
PASS = 60
DISCARD = 61
NOBLE = 67
NUM_ACTIONS = 72

MAIN, DISCARDING, CHOOSING_NOBLE = 0, 1, 2
SLOTS = 4
MAX_RESERVED = 3
MAX_TOKENS = 10
MAX_NOBLES = 5
REWARDS = ("win", "rank_points")
CARD_FEATS = 1 + 3 + 5 + 1 + 5  # present, tier, bonus colour, points, cost
PLAYER_FEATS = 6 + 5 + 1 + 1 + 1  # tokens, bonuses, points, reserved count, cards bought



def rank_points(points: np.ndarray, bought: np.ndarray, win_points: int, rank_weight: float) -> np.ndarray:
    """The ``rank_points`` returns of a finished game (see the module docstring)."""
    n = len(points)
    ahead = ((points[None, :] > points[:, None])
             | ((points[None, :] == points[:, None]) & (bought[None, :] < bought[:, None]))).sum(1)
    level = ((points[None, :] == points[:, None]) & (bought[None, :] == bought[:, None])).sum(1)
    place = ahead + (level - 1) / 2.0  # 0 for first; tied players share the mean of their places
    rank = 1.0 - 2.0 * place / (n - 1)
    return rank_weight * rank + (1.0 - rank_weight) * (points - points.mean()) / win_points

class Splendor(Game):
    def __init__(
        self,
        num_players: int = 2,
        win_points: int = 15,
        max_rounds: int = 100,
        cards: Optional[Sequence[Card]] = None,
        nobles: Optional[Sequence[Noble]] = None,
        reward: str = "win",
        rank_weight: float = 0.75,
    ) -> None:
        n = int(num_players)
        if not 2 <= n <= 4:
            raise ValueError("Splendor is for 2 to 4 players")
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}, not {reward!r}")
        if not 0.0 <= rank_weight <= 1.0:
            raise ValueError("rank_weight is between 0 and 1")
        # Not in the spec's params: the reward changes no layout, so checkpoints play under either reward.
        self.reward, self.rank_weight = reward, float(rank_weight)
        self.n = n
        self.win_points = int(win_points)
        self.max_rounds = int(max_rounds)
        self.cards = [Card(*c) for c in (cards if cards is not None else CARDS)]
        self.nobles = [Noble(*p) for p in (nobles if nobles is not None else NOBLES)]
        self.gems_per_color = {2: 4, 3: 5, 4: 7}[n]
        self.num_nobles = min(n + 1, len(self.nobles))
        self._feats = np.array([self._card_feats(c) for c in self.cards], dtype=np.float32)
        self._hidden = np.array([self._hidden_feats(i) for i in range(len(self.cards))], dtype=np.float32)
        self._noble_feats = np.array([[1.0, *(np.asarray(nb.need, dtype=np.float32) / 4.0)] for nb in self.nobles],
                                     dtype=np.float32)
        self._costs = [c.cost for c in self.cards]
        # The same features as float32-rounded Python lists, for _view.
        self._feat_lists = self._feats.tolist()
        self._hidden_lists = self._hidden.tolist()
        self._noble_lists = self._noble_feats.tolist()
        self._no_card = [0.0] * CARD_FEATS
        self._no_noble = [0.0] * 6
        self._needs = [nb.need for nb in self.nobles]
        obs_dim = (
            6  # bank
            + n * PLAYER_FEATS
            + n * MAX_RESERVED * CARD_FEATS  # reserved cards, observer first
            + 3 * SLOTS * CARD_FEATS  # face-up cards
            + 3  # deck sizes
            + MAX_NOBLES * 6  # nobles: present, needs
            + 3  # phase
            + 2  # final round, round number
        )
        self.spec = GameSpec(
            name="splendor",
            num_players=n,
            num_actions=NUM_ACTIONS,
            obs_space=Box((obs_dim,)),
            privileged_space=Box((obs_dim,)),
            perfect_information=False,
            max_game_length=self.max_rounds * n * 5,  # a main action, up to 3 discards, a noble choice
            params={"num_players": n, "win_points": self.win_points, "max_rounds": self.max_rounds},
        )
        self.rng = np.random.default_rng()
        self.reset()

    # ------------------------------------------------------------ state

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.n
        self._draw_rng: Optional[np.random.Generator] = None  # set in determinized copies: draws are random
        self.bank = [self.gems_per_color] * 5 + [5]
        self.tokens = [[0] * 6 for _ in range(n)]
        self.bonuses = [[0] * 5 for _ in range(n)]
        self.points = [0] * n
        self.bought: list[list[int]] = [[] for _ in range(n)]
        self.reserved: list[list[tuple[int, bool]]] = [[] for _ in range(n)]  # (card, hidden from others)
        self.won_nobles: list[list[int]] = [[] for _ in range(n)]
        self.decks: list[list[int]] = []
        for t in range(3):
            ids = [i for i, c in enumerate(self.cards) if c.tier == t]
            self.decks.append([int(i) for i in self.rng.permutation(ids)])
        self.board = [[self._draw(t) for _ in range(SLOTS)] for t in range(3)]
        picks = self.rng.choice(len(self.nobles), size=self.num_nobles, replace=False)
        self.noble_slots = [int(p) for p in picks] + [-1] * (MAX_NOBLES - self.num_nobles)
        self.player = 0
        self.phase = MAIN
        self.turns = 0
        self.final_round = False
        self.done = False
        self.truncated = False
        self.history: list[int] = []

    def _draw(self, tier: int) -> int:
        deck = self.decks[tier]
        if not deck:
            return -1
        rng = self._draw_rng
        if rng is not None:  # a determinized copy: any unseen card is equally likely to come next
            i = int(rng.random() * len(deck))
            deck[i], deck[-1] = deck[-1], deck[i]
        return deck.pop()

    def current_player(self) -> int:
        return TERMINAL if self.done else self.player

    def is_terminal(self) -> bool:
        return self.done

    # ------------------------------------------------------------ rules

    def _shortfall(self, p: int, card: int) -> int:
        """Gold ``p`` would need to buy ``card``."""
        cost, tok, bon = self._costs[card], self.tokens[p], self.bonuses[p]
        short = 0
        for k in range(5):
            d = cost[k] - bon[k] - tok[k]
            if d > 0:
                short += d
        return short

    def _can_buy(self, p: int, card: int) -> bool:
        return card >= 0 and self._shortfall(p, card) <= self.tokens[p][GOLD]

    def _qualifying_nobles(self, p: int) -> list[int]:
        b0, b1, b2, b3, b4 = self.bonuses[p]
        out = []
        for s, pid in enumerate(self.noble_slots):
            if pid >= 0:
                n0, n1, n2, n3, n4 = self._needs[pid]
                if b0 >= n0 and b1 >= n1 and b2 >= n2 and b3 >= n3 and b4 >= n4:
                    out.append(s)
        return out

    def legal_mask(self) -> np.ndarray:
        m = [False] * NUM_ACTIONS
        if self.done:
            return np.zeros(NUM_ACTIONS, dtype=bool)
        p = self.player
        if self.phase == DISCARDING:
            for k in range(6):
                m[DISCARD + k] = self.tokens[p][k] > 0
            return np.array(m, dtype=bool)
        if self.phase == CHOOSING_NOBLE:
            for s in self._qualifying_nobles(p):
                m[NOBLE + s] = True
            return np.array(m, dtype=bool)

        bank = self.bank
        avail = [k for k in range(5) if bank[k] > 0]
        any_legal = False
        if len(avail) >= 3:
            bits = sum(1 << k for k in avail)
            for i, cb in enumerate(_TAKE3_BITS):
                if cb & bits == cb:
                    m[TAKE3 + i] = any_legal = True
        elif len(avail) == 2:
            m[TAKE2 + TAKE2_COMBOS.index(tuple(avail))] = any_legal = True
        elif len(avail) == 1:
            m[TAKE1 + avail[0]] = any_legal = True
        for k in range(5):
            if bank[k] >= 4:
                m[TAKE_DOUBLE + k] = any_legal = True
        can_reserve = len(self.reserved[p]) < MAX_RESERVED
        tok, bon = self.tokens[p], self.bonuses[p]
        w0, w1, w2, w3, w4 = (tok[k] + bon[k] for k in range(5))  # spending power by colour
        gold = tok[GOLD]
        costs = self._costs
        for t in range(3):
            row = self.board[t]
            for s in range(SLOTS):
                card = row[s]
                if card >= 0:
                    if can_reserve:
                        m[RESERVE_BOARD + t * SLOTS + s] = any_legal = True
                    c0, c1, c2, c3, c4 = costs[card]
                    short = ((c0 - w0 if c0 > w0 else 0) + (c1 - w1 if c1 > w1 else 0) + (c2 - w2 if c2 > w2 else 0)
                             + (c3 - w3 if c3 > w3 else 0) + (c4 - w4 if c4 > w4 else 0))
                    if short <= gold:
                        m[BUY_BOARD + t * SLOTS + s] = any_legal = True
            if can_reserve and self.decks[t]:
                m[RESERVE_DECK + t] = any_legal = True
        for i, (card, _) in enumerate(self.reserved[p]):
            if self._shortfall(p, card) <= gold:
                m[BUY_RESERVED + i] = any_legal = True
        if not any_legal:
            m[PASS] = True
        return np.array(m, dtype=bool)

    def _is_legal(self, a: int) -> bool:
        """``legal_mask()[a]``, checking only action ``a`` (``step`` validates every move with it)."""
        if self.done or not 0 <= a < NUM_ACTIONS:
            return False
        p = self.player
        if self.phase == DISCARDING:
            return DISCARD <= a < NOBLE and self.tokens[p][a - DISCARD] > 0
        if self.phase == CHOOSING_NOBLE:
            return a >= NOBLE and (a - NOBLE) in self._qualifying_nobles(p)
        if a >= DISCARD:
            return False
        if a == PASS:
            return bool(self.legal_mask()[PASS])  # needs every other move ruled out
        bank = self.bank
        if a < TAKE_DOUBLE:
            avail = tuple(k for k in range(5) if bank[k] > 0)
            if a < TAKE2:
                return len(avail) >= 3 and all(bank[k] > 0 for k in TAKE3_COMBOS[a - TAKE3])
            if a < TAKE1:
                return len(avail) == 2 and TAKE2_COMBOS[a - TAKE2] == avail
            return avail == (a - TAKE1,)
        if a < RESERVE_BOARD:
            return bank[a - TAKE_DOUBLE] >= 4
        can_reserve = len(self.reserved[p]) < MAX_RESERVED
        if a < RESERVE_DECK:
            t, s = divmod(a - RESERVE_BOARD, SLOTS)
            return can_reserve and self.board[t][s] >= 0
        if a < BUY_BOARD:
            return can_reserve and bool(self.decks[a - RESERVE_DECK])
        if a < BUY_RESERVED:
            t, s = divmod(a - BUY_BOARD, SLOTS)
            card = self.board[t][s]
        else:
            i = a - BUY_RESERVED
            if i >= len(self.reserved[p]):
                return False
            card = self.reserved[p][i][0]
        return card >= 0 and self._shortfall(p, card) <= self.tokens[p][GOLD]

    def step(self, action: int) -> None:
        a = int(action)
        if self.done:
            raise ValueError("game is over")
        if not self._is_legal(a):
            raise ValueError(f"illegal action {a} ({self.action_name(a)})")
        self.history.append(a)
        p = self.player
        if self.phase == DISCARDING:
            k = a - DISCARD
            self.tokens[p][k] -= 1
            self.bank[k] += 1
            self._after_action()
            return
        if self.phase == CHOOSING_NOBLE:
            self._take_noble(p, a - NOBLE)
            self._end_turn()
            return

        if a < TAKE2:
            self._take(p, TAKE3_COMBOS[a - TAKE3])
        elif a < TAKE1:
            self._take(p, TAKE2_COMBOS[a - TAKE2])
        elif a < TAKE_DOUBLE:
            self._take(p, (a - TAKE1,))
        elif a < RESERVE_BOARD:
            self._take(p, (a - TAKE_DOUBLE,) * 2)
        elif a < RESERVE_DECK:
            t, s = divmod(a - RESERVE_BOARD, SLOTS)
            self._reserve(p, self.board[t][s], hidden=False)
            self.board[t][s] = self._draw(t)
        elif a < BUY_BOARD:
            self._reserve(p, self._draw(a - RESERVE_DECK), hidden=True)
        elif a < BUY_RESERVED:
            t, s = divmod(a - BUY_BOARD, SLOTS)
            self._buy(p, self.board[t][s])
            self.board[t][s] = self._draw(t)
        elif a < PASS:
            card, _ = self.reserved[p].pop(a - BUY_RESERVED)
            self._buy(p, card)
        self._after_action()

    def _take(self, p: int, colors: Sequence[int]) -> None:
        for k in colors:
            self.bank[k] -= 1
            self.tokens[p][k] += 1

    def _reserve(self, p: int, card: int, hidden: bool) -> None:
        self.reserved[p].append((card, hidden))
        if self.bank[GOLD] > 0:
            self.bank[GOLD] -= 1
            self.tokens[p][GOLD] += 1

    def _buy(self, p: int, card: int) -> None:
        c = self.cards[card]
        tok = self.tokens[p]
        for k in range(5):
            due = max(0, c.cost[k] - self.bonuses[p][k])
            paid = min(due, tok[k])
            gold = due - paid
            tok[k] -= paid
            self.bank[k] += paid
            tok[GOLD] -= gold
            self.bank[GOLD] += gold
        assert tok[GOLD] >= 0
        self.bonuses[p][c.bonus] += 1
        self.points[p] += c.points
        self.bought[p].append(card)

    def _take_noble(self, p: int, slot: int) -> None:
        pid = self.noble_slots[slot]
        self.noble_slots[slot] = -1
        self.won_nobles[p].append(pid)
        self.points[p] += self.nobles[pid].points

    def _after_action(self) -> None:
        """Discard down to 10 tokens, then nobles, then the next player."""
        p = self.player
        if sum(self.tokens[p]) > MAX_TOKENS:
            self.phase = DISCARDING
            return
        q = self._qualifying_nobles(p)
        if len(q) > 1:
            self.phase = CHOOSING_NOBLE
            return
        if q:
            self._take_noble(p, q[0])
        self._end_turn()

    def _end_turn(self) -> None:
        self.phase = MAIN
        if self.points[self.player] >= self.win_points:
            self.final_round = True
        self.player = (self.player + 1) % self.n
        self.turns += 1
        if self.final_round and self.player == 0:
            self.done = True
        elif self.turns >= self.max_rounds * self.n:
            self.done = True
            self.truncated = True

    def winners(self) -> list[int]:
        if not self.done or self.truncated:
            return []
        best = max(self.points)
        if best < self.win_points:
            return []
        top = [p for p in range(self.n) if self.points[p] == best]
        fewest = min(len(self.bought[p]) for p in top)
        return [p for p in top if len(self.bought[p]) == fewest]

    def returns(self) -> np.ndarray:
        r = np.zeros(self.n, dtype=np.float32)
        w = self.winners()
        if not w:
            return r
        if self.reward == "rank_points":
            return rank_points(np.array(self.points, dtype=np.float64),
                               np.array([len(b) for b in self.bought], dtype=np.float64),
                               self.win_points, self.rank_weight).astype(np.float32)
        r[:] = -1.0 / (self.n - 1)
        r[w] = (self.n / len(w) - 1) / (self.n - 1)
        return r

    def potential(self, player: int) -> float:
        return min(self.points[player], self.win_points) / self.win_points

    # ------------------------------------------------------------ views

    @staticmethod
    def _card_feats(c: Card) -> np.ndarray:
        f = np.zeros(CARD_FEATS, dtype=np.float32)
        f[0] = 1.0
        f[1 + c.tier] = 1.0
        f[4 + c.bonus] = 1.0
        f[9] = c.points / 5.0
        f[10:15] = np.asarray(c.cost, dtype=np.float32) / 7.0
        return f

    def _hidden_feats(self, card: int) -> np.ndarray:
        """What other players see of a card reserved from a deck: that it exists, and its tier."""
        f = np.zeros(CARD_FEATS, dtype=np.float32)
        f[0] = 1.0
        f[1 + self.cards[card].tier] = 1.0
        return f

    def _view(self, player: int, reveal: bool) -> np.ndarray:
        """Built as one list of floats, in the order of ``obs_dim``, and turned into an array once."""
        n = self.n
        order = [(player + k) % n for k in range(n)]
        out = [x / 7.0 for x in self.bank]
        for q in order:
            out += [x / 7.0 for x in self.tokens[q]]
            out += [x / 7.0 for x in self.bonuses[q]]
            out += (self.points[q] / self.win_points, len(self.reserved[q]) / MAX_RESERVED, len(self.bought[q]) / 20.0)
        feats, hidden, none = self._feat_lists, self._hidden_lists, self._no_card
        for q in order:
            res = self.reserved[q]
            for card, h in res:
                out += hidden[card] if h and q != player and not reveal else feats[card]
            out += none * (MAX_RESERVED - len(res))
        for row in self.board:
            for card in row:
                out += feats[card] if card >= 0 else none
        out += (len(self.decks[0]) / 40.0, len(self.decks[1]) / 40.0, len(self.decks[2]) / 40.0)
        nobles = self._noble_lists
        for pid in self.noble_slots:
            out += nobles[pid] if pid >= 0 else self._no_noble
        out += (1.0 if self.phase == 0 else 0.0, 1.0 if self.phase == 1 else 0.0, 1.0 if self.phase == 2 else 0.0,
                float(self.final_round), self.turns / (self.n * self.max_rounds))
        return np.frombuffer(array("f", out), dtype=np.float32)  # faster than np.array(out) for a list

    def observation(self, player: int) -> np.ndarray:
        """A flat vector from ``player``'s seat: players are listed starting with ``player``."""
        return self._view(player, reveal=False)

    def state_observation(self) -> np.ndarray:
        """Player 0's view with every reserved card revealed (deck order stays hidden)."""
        return self._view(0, reveal=True)

    def infostate_key(self, player: int) -> str:
        def res(q: int) -> str:
            return ",".join(
                f"t{self.cards[c].tier}" if hidden and q != player else str(c) for c, hidden in self.reserved[q]
            )

        parts = [
            f"{self.player}/{self.phase}/{self.turns}/{int(self.final_round)}",
            ",".join(map(str, self.bank)),
            ";".join(map(str, self.board)),
            ",".join(map(str, self.noble_slots)),
            ",".join(str(len(d)) for d in self.decks),
        ]
        for q in range(self.n):
            parts.append(
                f"{self.tokens[q]}|{sorted(self.bought[q])}|{res(q)}|{sorted(self.won_nobles[q])}"
            )
        return "#".join(parts)

    def tensor_game(self):
        """The batched-tensor version, for search on the GPU (:mod:`tabletop_games.splendor.tensor`)."""
        from tabletop_games.splendor.tensor import TensorSplendor

        return TensorSplendor(self)

    def determinize(self, player: int, rng: np.random.Generator) -> "Splendor":
        """A copy with what ``player`` has not seen redrawn: the other players' hidden reserved cards come from the
        unseen cards of their tier, and the copy draws every later card at random from its deck (the same, in
        distribution, as shuffling the decks, but paid only for the cards actually drawn)."""
        g = self.clone()
        g._draw_rng = rng
        slots = [(q, j) for q in range(self.n) if q != player for j, (_, hidden) in enumerate(g.reserved[q]) if hidden]
        if slots:
            for q, j in slots:  # every unseen card back into its deck first, so each is equally likely below
                c = g.reserved[q][j][0]
                g.decks[self.cards[c].tier].append(c)
            for q, j in slots:
                g.reserved[q][j] = (g._draw(self.cards[g.reserved[q][j][0]].tier), True)
        return g

    def clone(self) -> "Splendor":
        g = object.__new__(Splendor)
        g.__dict__.update(self.__dict__)
        g.bank = self.bank[:]
        g.tokens = [x[:] for x in self.tokens]
        g.bonuses = [x[:] for x in self.bonuses]
        g.points = self.points[:]
        g.bought = [x[:] for x in self.bought]
        g.reserved = [x[:] for x in self.reserved]
        g.won_nobles = [x[:] for x in self.won_nobles]
        g.decks = [x[:] for x in self.decks]
        g.board = [x[:] for x in self.board]
        g.noble_slots = self.noble_slots[:]
        g.history = self.history[:]
        # The generator is shared: only reset() draws from it, and seeding a new one per clone cost more than the
        # rest of the copy.
        return g

    # ------------------------------------------------------------ text

    def _card_text(self, card: int) -> str:
        c = self.cards[card]
        cost = " ".join(f"{n}{SHORT[k]}" for k, n in enumerate(c.cost) if n)
        return f"[T{c.tier + 1} {SHORT[c.bonus]} {c.points}pt: {cost}]"

    def action_name(self, action: int) -> str:
        a = int(action)
        if a < TAKE2:
            return "take " + "".join(SHORT[k] for k in TAKE3_COMBOS[a - TAKE3])
        if a < TAKE1:
            return "take " + "".join(SHORT[k] for k in TAKE2_COMBOS[a - TAKE2])
        if a < TAKE_DOUBLE:
            return "take " + SHORT[a - TAKE1]
        if a < RESERVE_BOARD:
            return "take " + SHORT[a - TAKE_DOUBLE] * 2
        if a < RESERVE_DECK:
            t, s = divmod(a - RESERVE_BOARD, SLOTS)
            return f"reserve tier {t + 1} slot {s}"
        if a < BUY_BOARD:
            return f"reserve top of tier {a - RESERVE_DECK + 1}"
        if a < BUY_RESERVED:
            t, s = divmod(a - BUY_BOARD, SLOTS)
            return f"buy tier {t + 1} slot {s}"
        if a < PASS:
            return f"buy reserved {a - BUY_RESERVED}"
        if a == PASS:
            return "pass"
        if a < NOBLE:
            return "discard " + TOKEN_NAMES[a - DISCARD]
        return f"noble {a - NOBLE}"

    def observation_text(self, player: int) -> str:
        tok = lambda xs: " ".join(f"{n}{SHORT[k]}" for k, n in enumerate(xs))  # noqa: E731
        lines = [f"Splendor, {self.n} players, first to {self.win_points} points. You are player {player}."]
        lines.append(f"Bank: {tok(self.bank)}")
        for t in (2, 1, 0):
            row = "  ".join(self._card_text(c) if c >= 0 else "[empty]" for c in self.board[t])
            lines.append(f"Tier {t + 1} ({len(self.decks[t])} in deck): {row}")
        pats = [
            f"slot {s}: needs " + " ".join(f"{n}{SHORT[k]}" for k, n in enumerate(self.nobles[pid].need) if n)
            for s, pid in enumerate(self.noble_slots) if pid >= 0
        ]
        lines.append("Nobles (3pt): " + ("; ".join(pats) or "none"))
        for q in range(self.n):
            res = [
                f"[hidden T{self.cards[c].tier + 1}]" if hidden and q != player else self._card_text(c)
                for c, hidden in self.reserved[q]
            ]
            who = "you" if q == player else f"player {q}"
            lines.append(
                f"{who}: {self.points[q]}pt, tokens {tok(self.tokens[q])}, bonuses {tok(self.bonuses[q])}, "
                f"reserved {' '.join(res) or 'none'}"
            )
        if self.done:
            lines.append("Game over.")
        else:
            phase = ["", " (discard down to 10 tokens)", " (choose a noble)"][self.phase]
            lines.append(f"Player {self.player} to act{phase}.")
            legal = ", ".join(f"{a}={self.action_name(a)}" for a in self.legal_actions())
            lines.append(f"Legal actions: {legal}")
        return "\n".join(lines)
