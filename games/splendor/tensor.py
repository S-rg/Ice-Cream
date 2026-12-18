"""Splendor as batched tensors (see :mod:`tabletop_rl.core.tensor_game`), for search on the GPU.

The state holds what :class:`~tabletop_games.splendor.Splendor` holds, as tensors whose first dimension is the
batch, so the two agree move for move: the same legal moves, observations, results, and cards drawn (a deck is
a row of card ids used from its end, like the list the Python game pops). Purchased cards and nobles won are kept
as counts, which is all the rules and observations use.

Splendor hides information (deck order, cards reserved from a deck), so the search must not see the true state:
:meth:`TensorSplendor.determinize` redraws what the player to move cannot see, and self-play searches from that.
Every game starts from a fresh shuffle (``random_start``). ``step``'s reward is the mover's return, and
:meth:`TensorSplendor.returns` gives every player's.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from tabletop_rl.core.tensor_game import State, TensorGame
from tabletop_games.splendor.game import (
    BUY_BOARD, BUY_RESERVED, CHOOSING_NOBLE, DISCARD, DISCARDING, GOLD, MAIN, MAX_NOBLES, MAX_RESERVED, MAX_TOKENS,
    NOBLE, NUM_ACTIONS, PASS, RESERVE_BOARD, RESERVE_DECK, SLOTS, TAKE1, TAKE2, TAKE2_COMBOS, TAKE3, TAKE3_COMBOS,
    TAKE_DOUBLE, Splendor,
)

DECK = 40  # room for the largest deck (tier 1)


def _token_deltas() -> np.ndarray:
    """Tokens each action moves from the bank to the player (negative: back to the bank)."""
    d = np.zeros((NUM_ACTIONS, 6), dtype=np.int64)
    for i, combo in enumerate(TAKE3_COMBOS):
        d[TAKE3 + i, list(combo)] = 1
    for i, combo in enumerate(TAKE2_COMBOS):
        d[TAKE2 + i, list(combo)] = 1
    for k in range(5):
        d[TAKE1 + k, k] = 1
        d[TAKE_DOUBLE + k, k] = 2
    for k in range(6):
        d[DISCARD + k, k] = -1
    return d


class TensorSplendor(TensorGame):
    num_actions = NUM_ACTIONS
    random_start = True  # init() deals new cards, so a restarted game needs a fresh init

    def __init__(self, game: Splendor) -> None:
        self.n = self.num_players = game.n  # with more than two, the search backs up a value per seat
        self.win_points, self.max_rounds = game.win_points, game.max_rounds
        self.reward, self.rank_weight = game.reward, game.rank_weight
        self.gems_per_color, self.num_nobles = game.gems_per_color, game.num_nobles
        self.obs_shape = tuple(game.spec.obs_space.shape)
        self._np = {
            "cost": np.array([c.cost for c in game.cards], dtype=np.int64),
            "tier": np.array([c.tier for c in game.cards], dtype=np.int64),
            "bonus": np.array([c.bonus for c in game.cards], dtype=np.int64),
            "points": np.array([c.points for c in game.cards], dtype=np.int64),
            "feats": game._feats,
            "hidden": game._hidden,
            "need": np.array([nb.need for nb in game.nobles], dtype=np.int64),
            "noble_points": np.array([nb.points for nb in game.nobles], dtype=np.int64),
            "noble_feats": game._noble_feats,
            "deltas": _token_deltas(),
            "take3": np.array(TAKE3_COMBOS, dtype=np.int64),
            "take2": np.array(TAKE2_COMBOS, dtype=np.int64),
        }
        self._tiers = [np.flatnonzero(self._np["tier"] == t) for t in range(3)]
        self._tables: dict[torch.device, dict[str, torch.Tensor]] = {}

    def _t(self, device: torch.device) -> dict[str, torch.Tensor]:
        device = torch.device(device)
        if device not in self._tables:
            self._tables[device] = {k: torch.as_tensor(v, device=device) for k, v in self._np.items()}
        return self._tables[device]

    # ------------------------------------------------------------ state

    def init(self, batch: int, device, generator: Optional[torch.Generator] = None) -> State:
        """``batch`` games at their start, each with its own shuffle of the decks and draw of nobles."""
        device = torch.device(device)
        n, b = self.n, batch
        decks = torch.full((b, 3, DECK), -1, dtype=torch.long, device=device)
        deck_len = torch.zeros(b, 3, dtype=torch.long, device=device)
        for t, ids in enumerate(self._tiers):
            order = torch.rand(b, len(ids), generator=generator, device=device).argsort(1)
            decks[:, t, :len(ids)] = torch.as_tensor(ids, device=device)[order]
            deck_len[:, t] = len(ids)
        board = torch.full((b, 3, SLOTS), -1, dtype=torch.long, device=device)
        for t in range(3):
            for s in range(SLOTS):  # drawn one at a time from the end, as Python's reset does
                board[:, t, s] = decks[:, t, deck_len[0, t] - 1]
                deck_len[:, t] -= 1
        picks = torch.rand(b, len(self._np["need"]), generator=generator, device=device).argsort(1)[:, :self.num_nobles]
        nobles = torch.full((b, MAX_NOBLES), -1, dtype=torch.long, device=device)
        nobles[:, :self.num_nobles] = picks
        zeros = lambda *shape: torch.zeros(*shape, dtype=torch.long, device=device)  # noqa: E731
        bank = zeros(b, 6)
        bank[:, :5] = self.gems_per_color
        bank[:, GOLD] = 5
        return {
            "bank": bank, "tokens": zeros(b, n, 6), "bonuses": zeros(b, n, 5), "points": zeros(b, n),
            "bought": zeros(b, n), "reserved": torch.full((b, n, MAX_RESERVED), -1, dtype=torch.long, device=device),
            "hidden": torch.zeros(b, n, MAX_RESERVED, dtype=torch.bool, device=device), "decks": decks,
            "deck_len": deck_len, "board": board, "nobles": nobles, "player": zeros(b), "phase": zeros(b),
            "turns": zeros(b), "final_round": torch.zeros(b, dtype=torch.bool, device=device),
            "ended": torch.zeros(b, dtype=torch.bool, device=device),
            "truncated": torch.zeros(b, dtype=torch.bool, device=device),
        }

    def from_games(self, games: Sequence[Splendor], device) -> State:
        device = torch.device(device)
        n = self.n
        b = len(games)
        decks = np.full((b, 3, DECK), -1, dtype=np.int64)
        reserved = np.full((b, n, MAX_RESERVED), -1, dtype=np.int64)
        hidden = np.zeros((b, n, MAX_RESERVED), dtype=bool)
        for i, g in enumerate(games):
            for t in range(3):
                decks[i, t, :len(g.decks[t])] = g.decks[t]
            for q in range(n):
                for j, (c, h) in enumerate(g.reserved[q]):
                    reserved[i, q, j], hidden[i, q, j] = c, h
        long = lambda x: torch.as_tensor(np.asarray(x, dtype=np.int64), device=device)  # noqa: E731
        flag = lambda x: torch.as_tensor(np.asarray(x, dtype=bool), device=device)  # noqa: E731
        return {
            "bank": long([g.bank for g in games]), "tokens": long([g.tokens for g in games]),
            "bonuses": long([g.bonuses for g in games]), "points": long([g.points for g in games]),
            "bought": long([[len(x) for x in g.bought] for g in games]), "reserved": long(reserved),
            "hidden": flag(hidden), "decks": long(decks),
            "deck_len": long([[len(d) for d in g.decks] for g in games]), "board": long([g.board for g in games]),
            "nobles": long([g.noble_slots for g in games]), "player": long([g.player for g in games]),
            "phase": long([g.phase for g in games]), "turns": long([g.turns for g in games]),
            "final_round": flag([g.final_round for g in games]), "ended": flag([g.done for g in games]),
            "truncated": flag([g.truncated for g in games]),
        }

    def done(self, state: State) -> torch.Tensor:
        return state["ended"]

    def current_player(self, state: State) -> torch.Tensor:
        return state["player"]

    # ------------------------------------------------------------ rules

    @staticmethod
    def _mine(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Player ``p``'s row of a [B, n, ...] tensor."""
        return x[torch.arange(x.shape[0], device=x.device), p]

    def _shortfall(self, cards: torch.Tensor, tokens: torch.Tensor, bonuses: torch.Tensor, cost: torch.Tensor):
        """Gold needed to buy ``cards`` [B, K] (ids, -1 for none) for a player with ``tokens``/``bonuses``."""
        c = cost[cards.clamp(min=0)]  # [B, K, 5]
        return (c - bonuses[:, None, :] - tokens[:, None, :5]).clamp(min=0).sum(-1)

    def _qualifying(self, nobles: torch.Tensor, bonuses: torch.Tensor, need: torch.Tensor) -> torch.Tensor:
        """[B, 5]: which noble slots ``bonuses`` [B, 5] meet."""
        return (nobles >= 0) & (bonuses[:, None, :] >= need[nobles.clamp(min=0)]).all(-1)

    def legal_mask(self, state: State) -> torch.Tensor:
        T = self._t(state["bank"].device)
        p = state["player"]
        b = p.shape[0]
        tok, bon = self._mine(state["tokens"], p), self._mine(state["bonuses"], p)
        bank = state["bank"]
        avail = bank[:, :5] > 0
        na = avail.sum(1, keepdim=True)
        main = torch.zeros(b, NUM_ACTIONS, dtype=torch.bool, device=p.device)
        main[:, TAKE3:TAKE2] = avail[:, T["take3"]].all(-1) & (na >= 3)
        main[:, TAKE2:TAKE1] = avail[:, T["take2"]].all(-1) & (na == 2)
        main[:, TAKE1:TAKE_DOUBLE] = avail & (na == 1)
        main[:, TAKE_DOUBLE:RESERVE_BOARD] = bank[:, :5] >= 4
        res = self._mine(state["reserved"], p)
        can_reserve = ((res >= 0).sum(1) < MAX_RESERVED)[:, None]
        board = state["board"].flatten(1)
        gold = tok[:, GOLD:GOLD + 1]
        main[:, RESERVE_BOARD:RESERVE_DECK] = (board >= 0) & can_reserve
        main[:, RESERVE_DECK:BUY_BOARD] = (state["deck_len"] > 0) & can_reserve
        main[:, BUY_BOARD:BUY_RESERVED] = (board >= 0) & (self._shortfall(board, tok, bon, T["cost"]) <= gold)
        main[:, BUY_RESERVED:PASS] = (res >= 0) & (self._shortfall(res, tok, bon, T["cost"]) <= gold)
        main[:, PASS] = ~main.any(1)
        discard = torch.zeros_like(main)
        discard[:, DISCARD:NOBLE] = tok > 0
        choose = torch.zeros_like(main)
        choose[:, NOBLE:] = self._qualifying(state["nobles"], bon, T["need"])
        phase = state["phase"][:, None]
        mask = torch.where(phase == DISCARDING, discard, torch.where(phase == CHOOSING_NOBLE, choose, main))
        return mask & ~state["ended"][:, None]

    def returns(self, state: State) -> torch.Tensor:
        """[B, n] float: each player's result, all 0 until the game has ended (and for a draw)."""
        n = self.n
        pts, bought = state["points"], state["bought"]
        best = pts.max(1, keepdim=True).values
        top = pts == best
        fewest = torch.where(top, bought, torch.full_like(bought, 10**6)).min(1, keepdim=True).values
        won = top & (bought == fewest)
        share = (n / won.sum(1, keepdim=True).clamp(min=1) - 1) / (n - 1)
        r = torch.where(won, share, torch.full_like(share, -1.0 / (n - 1)))
        if self.reward == "rank_points":  # as Python's rank_points
            p, c = pts.double(), bought.double()
            ahead = ((p[:, None, :] > p[:, :, None]) | ((p[:, None, :] == p[:, :, None]) & (c[:, None, :] < c[:, :, None]))).sum(2)
            level = ((p[:, None, :] == p[:, :, None]) & (c[:, None, :] == c[:, :, None])).sum(2)
            place = ahead + (level - 1) / 2.0
            rank = 1.0 - 2.0 * place / (n - 1)
            r = (self.rank_weight * rank + (1.0 - self.rank_weight) * (p - p.mean(1, keepdim=True)) / self.win_points)
            r = r.float()
        scored = state["ended"] & ~state["truncated"] & (best[:, 0] >= self.win_points)
        return torch.where(scored[:, None], r, torch.zeros_like(r)).float()

    def step(self, state: State, action: torch.Tensor) -> tuple[State, torch.Tensor, torch.Tensor]:
        """Play ``action`` in every game. Actions must be legal (as the search only plays legal moves); a game that
        has ended is left as it is."""
        T = self._t(state["bank"].device)
        s = {k: v.clone() for k, v in state.items()}
        p = s["player"]
        b = p.shape[0]
        ar = torch.arange(b, device=p.device)
        a = action.long().to(p.device).clamp(0, NUM_ACTIONS - 1)
        live = ~s["ended"]
        phase = s["phase"]
        main = live & (phase == MAIN)
        between = lambda lo, hi: (a >= lo) & (a < hi)  # noqa: E731

        # Gems taken or discarded.
        delta = T["deltas"][a] * (live & ((main & (a < RESERVE_BOARD)) | (phase == DISCARDING)))[:, None]
        s["bank"] -= delta
        s["tokens"][ar, p] += delta

        rb, rd = main & between(RESERVE_BOARD, RESERVE_DECK), main & between(RESERVE_DECK, BUY_BOARD)
        bb, br = main & between(BUY_BOARD, BUY_RESERVED), main & between(BUY_RESERVED, PASS)
        slot = torch.where(rb, a - RESERVE_BOARD, a - BUY_BOARD).clamp(0, 3 * SLOTS - 1)
        board = s["board"].view(b, 3 * SLOTS)
        board_card = board[ar, slot]

        # Draw a card where one leaves the board or is reserved from a deck: the last of the deck's row.
        tier = torch.where(rd, a - RESERVE_DECK, slot // SLOTS).clamp(0, 2)
        drawing = rb | rd | bb
        dl = s["deck_len"][ar, tier]
        has = dl > 0
        drawn = torch.where(has, s["decks"][ar, tier, (dl - 1).clamp(min=0)], torch.full_like(dl, -1))
        s["deck_len"][ar, tier] = dl - (drawing & has).long()
        board[ar, slot] = torch.where(rb | bb, drawn, board_card)

        # Reserve: the card goes to the end of the player's reserved row, with a gold if any is left.
        res = s["reserved"][ar, p]  # [B, 3] (a copy)
        hid = s["hidden"][ar, p]
        reserving = rb | rd
        nres = (res >= 0).sum(1)
        put = (torch.arange(MAX_RESERVED, device=p.device)[None, :] == nres[:, None]) & reserving[:, None]
        res = torch.where(put, torch.where(rd, drawn, board_card)[:, None], res)
        hid = torch.where(put, rd[:, None], hid)
        gold = reserving & (s["bank"][:, GOLD] > 0)
        s["bank"][:, GOLD] -= gold.long()
        s["tokens"][ar, p, GOLD] += gold.long()

        # Buy a board card or a reserved one (the reserved row closes the gap).
        i = (a - BUY_RESERVED).clamp(0, MAX_RESERVED - 1)
        card = torch.where(bb, board_card, res[ar, i])
        buying = bb | br
        j = torch.arange(MAX_RESERVED, device=p.device)[None, :]
        src = j + (j >= i[:, None]).long()
        shifted = torch.cat([res, torch.full_like(res[:, :1], -1)], 1).gather(1, src)
        shifted_h = torch.cat([hid, torch.zeros_like(hid[:, :1])], 1).gather(1, src)
        res = torch.where(br[:, None], shifted, res)
        hid = torch.where(br[:, None], shifted_h, hid)
        s["reserved"][ar, p], s["hidden"][ar, p] = res, hid

        tok = s["tokens"][ar, p]
        bon = s["bonuses"][ar, p]
        due = (T["cost"][card.clamp(min=0)] - bon).clamp(min=0) * buying[:, None]
        paid = torch.minimum(due, tok[:, :5])
        short = (due - paid).sum(1)
        tok[:, :5] -= paid
        tok[:, GOLD] -= short
        s["bank"][:, :5] += paid
        s["bank"][:, GOLD] += short
        s["tokens"][ar, p] = tok
        bonus = T["bonus"][card.clamp(min=0)]
        s["bonuses"][ar, p, bonus] += buying.long()
        s["points"][ar, p] += T["points"][card.clamp(min=0)] * buying.long()
        s["bought"][ar, p] += buying.long()

        # After a main action or a discard: discard down to 10 tokens, then a noble joins (or a choice), then the
        # turn ends. Choosing a noble ends the turn.
        acted = live & (phase != CHOOSING_NOBLE)
        too_many = acted & (tok.sum(1) > MAX_TOKENS)
        qual = self._qualifying(s["nobles"], self._mine(s["bonuses"], p), T["need"])
        nq = qual.sum(1)
        settle = acted & ~too_many
        s["phase"] = torch.where(too_many, torch.full_like(phase, DISCARDING), phase)
        s["phase"] = torch.where(settle & (nq > 1), torch.full_like(phase, CHOOSING_NOBLE), s["phase"])
        chosen = live & (phase == CHOOSING_NOBLE)
        auto = settle & (nq == 1)
        take = chosen | auto
        noble_slot = torch.where(chosen, a - NOBLE, qual.long().argmax(1)).clamp(0, MAX_NOBLES - 1)
        nid = s["nobles"][ar, noble_slot]
        s["points"][ar, p] += T["noble_points"][nid.clamp(min=0)] * take.long()
        s["nobles"][ar, noble_slot] = torch.where(take, torch.full_like(nid, -1), nid)

        end = chosen | (settle & (nq <= 1))
        self._end_turn(s, end)
        new_ended = s["ended"] & ~state["ended"]
        reward = torch.where(new_ended, self.returns(s)[ar, p], torch.zeros(b, device=p.device))
        return s, reward, s["ended"]

    def _end_turn(self, s: State, end: torch.Tensor) -> None:
        p = s["player"]
        ar = torch.arange(p.shape[0], device=p.device)
        s["phase"] = torch.where(end, torch.full_like(s["phase"], MAIN), s["phase"])
        s["final_round"] = s["final_round"] | (end & (s["points"][ar, p] >= self.win_points))
        nxt = torch.where(end, (p + 1) % self.n, p)
        s["player"] = nxt
        s["turns"] = s["turns"] + end.long()
        over = end & s["final_round"] & (nxt == 0)
        out_of_time = end & ~over & (s["turns"] >= self.max_rounds * self.n)
        s["ended"] = s["ended"] | over | out_of_time
        s["truncated"] = s["truncated"] | out_of_time

    # ------------------------------------------------------------ views

    def observation(self, state: State) -> torch.Tensor:
        """Python's ``observation(current_player())``: players listed from the one to move."""
        T = self._t(state["bank"].device)
        p = state["player"]
        b, n = p.shape[0], self.n
        order = (p[:, None] + torch.arange(n, device=p.device)[None, :]) % n  # [B, n]
        by = lambda x: x.gather(1, order.view(b, n, *([1] * (x.dim() - 2))).expand(b, n, *x.shape[2:]))  # noqa: E731
        f = lambda x: x.float()  # noqa: E731
        players = torch.cat([
            f(by(state["tokens"])) / 7.0,
            f(by(state["bonuses"])) / 7.0,
            f(by(state["points"]))[..., None] / self.win_points,
            f((by(state["reserved"]) >= 0).sum(-1))[..., None] / MAX_RESERVED,
            f(by(state["bought"]))[..., None] / 20.0,
        ], -1)  # [B, n, 14]
        res, hid = by(state["reserved"]), by(state["hidden"])
        others = (torch.arange(n, device=p.device) > 0)[None, :, None]  # order 0 is the player to move
        feats = torch.where((hid & others)[..., None], T["hidden"][res.clamp(min=0)], T["feats"][res.clamp(min=0)])
        feats = feats * (res >= 0)[..., None]
        board = state["board"].flatten(1)
        board_f = T["feats"][board.clamp(min=0)] * (board >= 0)[..., None]
        nob = state["nobles"]
        nob_f = T["noble_feats"][nob.clamp(min=0)] * (nob >= 0)[..., None]
        phase = torch.nn.functional.one_hot(state["phase"], 3).float()
        tail = torch.stack([f(state["final_round"]), f(state["turns"]) / (n * self.max_rounds)], 1)
        return torch.cat([
            f(state["bank"]) / 7.0, players.flatten(1), feats.flatten(1), board_f.flatten(1),
            f(state["deck_len"]) / 40.0, nob_f.flatten(1), phase, tail,
        ], 1)

    # ------------------------------------------------------------ hidden information

    def determinize(self, state: State, generator: Optional[torch.Generator] = None) -> State:
        """What the player to move cannot see, redrawn: each deck's order, and the other players' cards reserved
        from a deck (from the same tier's unseen cards). Python's ``determinize`` for the player to move."""
        T = self._t(state["bank"].device)
        s = dict(state)
        decks, deck_len = state["decks"].clone(), state["deck_len"]
        res, hid = state["reserved"].clone(), state["hidden"]
        p = state["player"]
        b, n = p.shape[0], self.n
        dev = p.device
        flat = res.view(b, n * MAX_RESERVED)
        other = (torch.arange(n, device=dev)[None, :] != p[:, None]).repeat_interleave(MAX_RESERVED, 1)
        unseen = hid.view(b, -1) & other & (flat >= 0)
        tier_of = T["tier"][flat.clamp(min=0)]
        for t in range(3):
            slots = unseen & (tier_of == t)  # [B, 3n]
            in_deck = torch.arange(DECK, device=dev)[None, :] < deck_len[:, t:t + 1]
            cand = torch.cat([decks[:, t], flat], 1)
            member = torch.cat([in_deck, slots], 1)
            keys = torch.rand(cand.shape, generator=generator, device=dev).masked_fill(~member, 2.0)
            shuffled = cand.gather(1, keys.argsort(1))  # the pool, in a random order, first
            k = slots.sum(1, keepdim=True)
            rank = (slots.long().cumsum(1) - 1).clamp(min=0)
            flat = torch.where(slots, shuffled.gather(1, rank), flat)
            idx = (k + torch.arange(DECK, device=dev)[None, :]).clamp(max=cand.shape[1] - 1)
            decks[:, t] = torch.where(in_deck, shuffled.gather(1, idx), torch.full_like(decks[:, t], -1))
        s["decks"], s["reserved"] = decks, flat.view(b, n, MAX_RESERVED)
        return s
