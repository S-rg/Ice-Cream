"""An outside opponent: the pretrained AlphaZero of cestpasphoto/alpha-zero-general, playing our Splendor.

That project (https://github.com/cestpasphoto/alpha-zero-general, PolyForm Noncommercial licence) ships networks
trained for 2, 3 and 4 players and plays with MCTS on its own board. Its code is not part of this repository:
clone it and point ``root`` (or ``$TABLETOP_AZG_ROOT``) at the clone; it needs ``numba``, ``onnxruntime`` and
``colorama`` (its one use of ``torchvision`` is stood in for here). Use it by import path::

    tabletop_games.splendor.azg:AZGPlayer
    tabletop_games.splendor.azg:AZGPlayer:simulations=100

Each move, what this seat cannot see (the decks' order, other players' cards reserved face down) is redealt
(``Splendor.determinize``), the result is written in that project's board format, players listed from the one
to move, and its MCTS (with its tuned play settings: 400 simulations, cpuct 1.25, fpu 0.1) picks the move.

Its rules differ in a few places from ours, and the adapter bridges them:

- it never takes gems beyond 10 tokens and hands gems back as a whole turn; we discard down to 10 at the end of
  the turn. Its hand-back moves, and taking fewer gems than the bank allows (legal there, not here), have no
  move here: of its search's visit counts only moves legal here count, the most visited of them is played.
- reserving with 10 tokens gives it no gold; here the gold comes and a discard follows, and the adapter hands
  that gold back.
- a noble joins automatically there; here the player chooses, and the adapter takes the first that qualifies.
- its decks are drawn at random by colour, ours as shuffled piles: the same in distribution.
"""

from __future__ import annotations

import os
import sys
import types
from typing import Optional

import numpy as np

from tabletop_rl.agents.base import Agent, AgentCaps, DecisionContext
from tabletop_games.splendor.cards import GOLD
from tabletop_games.splendor.game import (
    BUY_BOARD, BUY_RESERVED, CHOOSING_NOBLE, DISCARD, DISCARDING, PASS, RESERVE_BOARD, RESERVE_DECK, TAKE1, TAKE2,
    TAKE2_COMBOS, TAKE3, TAKE3_COMBOS, TAKE_DOUBLE,
)

DEFAULT_ROOT = os.environ.get("TABLETOP_AZG_ROOT", "external/alpha-zero-general")
_LOADED: dict = {}  # (root, players) -> (game, net, eval settings), shared by every player in the process


def _make_divisible(v, divisor, min_value=None):  # torchvision.models._utils._make_divisible
    min_value = divisor if min_value is None else min_value
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    return new_v + divisor if new_v < 0.9 * v else new_v


def _load(root: str, players: int):
    key = (os.path.abspath(root), players)
    if key in _LOADED:
        return _LOADED[key]
    if not os.path.isdir(os.path.join(root, "splendor")):
        raise FileNotFoundError(f"no alpha-zero-general clone at {root!r}: git clone "
                                "https://github.com/cestpasphoto/alpha-zero-general and pass root= (or set "
                                "$TABLETOP_AZG_ROOT)")
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    sys.path.insert(0, os.path.abspath(root))
    if "torchvision.models._utils" not in sys.modules:
        for name in ("torchvision", "torchvision.models", "torchvision.models._utils"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["torchvision.models._utils"]._make_divisible = _make_divisible
    import torch
    import splendor.SplendorGame as sg
    sg.NUMBER_PLAYERS = players  # the game reads the player count from this module constant
    from GameSwitcher import import_game

    game_cls, nnet_cls, _, _ = import_game("splendor")
    game = game_cls()
    path = os.path.join(root, "splendor", f"pretrained_{players}players.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    nn_args = dict(lr=None, dropout=0., epochs=None, batch_size=None, learn_rate=None, no_compression=False,
                   q_weight=0.)
    nn_args.update(ck["nn_args"])
    settings = dict(ck.get("args") or {}) | {k: v for k, v in (ck.get("eval") or {}).items()
                                             if k in ("numMCTSSims", "cpuct", "fpu", "fpu_root", "universes")}
    del ck
    net = nnet_cls(game, nn_args)
    net.load_checkpoint(os.path.dirname(path), os.path.basename(path))
    _LOADED[key] = (game, net, settings)
    return _LOADED[key]


class _Tables:
    """Our cards and nobles as that project's rows, and where each card sits in its deck bitfields."""

    def __init__(self, splendor) -> None:
        from splendor import SplendorLogic as sl

        self.cards = {}  # our card id -> (tier, list, index, [cost row, gain row])
        tables = [sl.np_all_cards_1, sl.np_all_cards_2, sl.np_all_cards_3]
        theirs = {}
        for t, table in enumerate(tables):
            for c in range(table.shape[0]):
                for i in range(table.shape[1]):
                    cost, gain = table[c, i]
                    key = (t, tuple(int(x) for x in cost[:5]), int(np.argmax(gain[:5])), int(gain[6]))
                    theirs[key] = (t, c, i, table[c, i])
        for cid, card in enumerate(splendor.cards):
            key = (card.tier, tuple(card.cost), card.bonus, card.points)
            if key not in theirs:
                raise ValueError(f"card {card} is not in alpha-zero-general's card set")
            self.cards[cid] = theirs[key]
        if len({v[:3] for v in self.cards.values()}) != len(self.cards):
            raise ValueError("two of our cards match the same alpha-zero-general card")
        self.nobles = {}
        for nid, noble in enumerate(splendor.nobles):
            hits = [row for row in sl.np_all_nobles if tuple(int(x) for x in row[:5]) == tuple(noble.need)]
            if not hits:
                raise ValueError(f"noble {noble} is not in alpha-zero-general's noble set")
            self.nobles[nid] = hits[0]
        self.gems3 = [tuple(int(x) for x in v[:5]) for v in sl.list_different_gems_up_to_3]


def _pack(bits: np.ndarray) -> int:
    """That project's my_packbits: the first bit is worth 128; stored as int8."""
    s = int(sum(int(b) << (7 - i) for i, b in enumerate(bits)))
    return s - 256 if s > 127 else s


def board_from_game(g, me: int, tables: _Tables) -> np.ndarray:
    """``g`` (already determinized for ``me``) in alpha-zero-general's board format, players from ``me``."""
    n = g.n
    nn = g.num_nobles
    state = np.zeros((32 + 10 * n + n * n, 7), dtype=np.int8)
    bank, tiers, decks = state[0:1], state[1:25], state[25:31]
    nobles, gems = state[31:32 + n], state[32 + n:32 + 2 * n]
    pnobles, pcards, preserved = state[32 + 2 * n:32 + 3 * n + n * n], state[32 + 3 * n + n * n:32 + 4 * n + n * n], \
        state[32 + 4 * n + n * n:32 + 10 * n + n * n]
    bank[0, :6] = g.bank
    turns = g.turns % 256
    bank[0, 6] = turns - 256 if turns > 127 else turns  # its move counter (one move per turn), read as uint8
    for t in range(3):
        for s, cid in enumerate(g.board[t]):
            if cid >= 0:
                i = 4 * t + s
                tiers[2 * i:2 * i + 2] = tables.cards[cid][3]
        counts, bits = np.zeros(5, dtype=np.int64), np.zeros((5, 8), dtype=np.int64)
        for cid in g.decks[t]:
            _, c, i, _ = tables.cards[cid]
            counts[c] += 1
            bits[c, i] = 1
        decks[2 * t, :5] = counts
        decks[2 * t + 1, :5] = [_pack(bits[c]) for c in range(5)]
    free = []  # noble slots taken by a player, to hold the won nobles
    for s in range(nn):
        pid = g.noble_slots[s]
        if pid >= 0:
            nobles[s] = tables.nobles[pid]
        else:
            free.append(s)
    for r in range(n):
        q = (me + r) % n
        gems[r, :6] = g.tokens[q]
        pcards[r, :5] = g.bonuses[q]
        pcards[r, 6] = sum(g.cards[c].points for c in g.bought[q])
        for pid in g.won_nobles[q]:
            pnobles[nn * r + free.pop(0)] = tables.nobles[pid]
        for k, (cid, _) in enumerate(g.reserved[q]):
            preserved[6 * r + 2 * k:6 * r + 2 * k + 2] = tables.cards[cid][3]
    return state


def our_move(a: int, tables: _Tables) -> Optional[int]:
    """Our action for alpha-zero-general's action ``a`` (None: no counterpart in our rules)."""
    if a < 12:
        return BUY_BOARD + a
    if a < 24:
        return RESERVE_BOARD + a - 12
    if a < 27:
        return RESERVE_DECK + a - 24
    if a < 30:
        return BUY_RESERVED + a - 27
    if a < 55:
        colours = tuple(i for i, x in enumerate(tables.gems3[a - 30]) if x)
        if len(colours) == 3:
            return TAKE3 + TAKE3_COMBOS.index(colours)
        if len(colours) == 2:
            return TAKE2 + TAKE2_COMBOS.index(colours)
        return TAKE1 + colours[0]
    if a < 60:
        return TAKE_DOUBLE + a - 55
    if a == 80:
        return PASS
    return None  # handing gems back


class AZGPlayer(Agent):
    caps = AgentCaps(needs_game=True, stochastic=True)

    def __init__(self, simulations: Optional[int] = None, root: str = DEFAULT_ROOT, name: str = "azg") -> None:
        self.simulations, self.root, self.name = simulations, root, name
        self._tables: Optional[_Tables] = None

    def reset(self, player, spec, seed):
        super().reset(player, spec, seed)
        np.random.seed(int(seed) % 2**32 if seed is not None else None)  # its search draws from numpy's global state

    def act(self, obs, mask: np.ndarray, ctx: DecisionContext) -> int:
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])
        g, me = ctx.game, ctx.player
        if g.phase == CHOOSING_NOBLE:
            return int(legal[0])
        if g.phase == DISCARDING:  # only after reserving with 10 tokens: give the gold back, as its rules would
            if mask[DISCARD + GOLD]:
                return DISCARD + GOLD
            return int(DISCARD + max((k for k in range(5) if mask[DISCARD + k]), key=lambda k: g.tokens[me][k]))
        game, net, settings = _load(self.root, g.n)
        if self._tables is None:
            self._tables = _Tables(g)
        from MCTS import MCTS
        from utils import dotdict

        args = dotdict({
            "numMCTSSims": int(self.simulations or settings.get("numMCTSSims", 400)),
            "cpuct": float(settings.get("cpuct") or 1.25), "fpu": float(settings.get("fpu", 0.1)),
            "fpu_root": float(settings.get("fpu_root", 0.0)), "universes": int(settings.get("universes", 1)),
            "prob_fullMCTS": 1.0, "forced_playouts": False, "forced_playouts_k": 1.5, "no_mem_optim": False,
        })
        rng = getattr(self, "rng", None) or ctx.rng
        board = board_from_game(g.determinize(me, rng), me, self._tables)
        visits = np.asarray(MCTS(game, net, args).getActionProb(board, temp=1, force_full_search=True)[0])
        best, best_v = None, -1.0
        for a in np.argsort(-visits):
            ours = our_move(int(a), self._tables)
            if ours is not None and mask[ours]:
                if visits[a] > best_v:
                    best, best_v = ours, visits[a]
                break
        return int(best if best is not None else legal[0])
