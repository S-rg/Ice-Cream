"""The adapter for cestpasphoto/alpha-zero-general's Splendor: skipped without a clone of that project."""

import os

import numpy as np
import pytest

from tabletop_games.splendor import Splendor
from tabletop_games.splendor import azg
from tabletop_games.splendor.game import MAIN

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "external", "alpha-zero-general")
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "splendor")) or
                                not all(__import__("importlib").util.find_spec(m) for m in ("numba", "onnxruntime")),
                                reason="no alpha-zero-general clone (or its dependencies)")


def _positions(count, seed):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        g = Splendor(4)
        g.reset(seed * 100 + k)
        for _ in range(int(rng.integers(0, 120))):
            if g.is_terminal():
                break
            g.step(int(rng.choice(np.flatnonzero(g.legal_mask()))))
        if not g.is_terminal() and g.phase == MAIN:
            out.append(g)
    return out


def _rows(state, n):
    return {"bank": state[0, :6], "gems": state[32 + n:32 + 2 * n, :6],
            "cards": state[32 + 3 * n + n * n:32 + 4 * n + n * n]}


def test_board_and_moves_agree_with_our_rules():
    game, _, _ = azg._load(ROOT, 4)
    tables = None
    checked = 0
    for g in _positions(40, 1):
        me = g.current_player()
        if tables is None:
            tables = azg._Tables(g)
        board = azg.board_from_game(g, me, tables)
        n = g.n
        # Scores (cards and nobles) and the move counter's turn agree.
        for r in range(n):
            assert game.getScore(board, r) == g.points[(me + r) % n]
        valid = game.getValidMoves(board, 0)
        ours = g.legal_mask()
        for a in np.flatnonzero(valid):
            m = azg.our_move(int(a), tables)
            if m is None or not ours[m]:
                continue  # hand-backs, or fewer gems than our rules allow
            checked += 1
            nxt, _ = game.getNextState(board, 0, int(a))
            after = g.clone()
            after.step(m)
            if after.phase != MAIN or after.current_player() == me:
                continue  # our turn goes on (a discard or noble choice): compared once it ends
            want = azg.board_from_game(after, me, tables)
            # Everything but the card drawn to refill the board (and the decks it came from).
            a_rows, b_rows = _rows(nxt, n), _rows(want, n)
            assert np.array_equal(a_rows["bank"], b_rows["bank"]), (a, m)
            assert np.array_equal(a_rows["gems"], b_rows["gems"]), (a, m)
            assert np.array_equal(a_rows["cards"], b_rows["cards"]), (a, m)
            for r in range(n):
                assert game.getScore(nxt, r) == after.points[(me + r) % n], (a, m)
        # Every main move of ours that its rules also have is one of its legal moves.
        theirs = {azg.our_move(int(a), tables) for a in np.flatnonzero(valid)}
        tokens = sum(g.tokens[me])
        for m in np.flatnonzero(ours):
            if m >= azg.DISCARD:
                continue
            taken = 3 if m < azg.TAKE2 else 2 if m < azg.TAKE1 else 1 if m < azg.TAKE_DOUBLE else 2
            if m < azg.RESERVE_BOARD and tokens + taken > 10:
                continue  # we may take past 10 and discard; it may not
            assert m in theirs, m
    assert checked > 200


def test_plays_a_four_player_game():
    from tabletop_rl.agents.registry import build_agent
    from tabletop_rl.arena import play_game

    g = Splendor(4)
    players = [build_agent({"name": "tabletop_games.splendor.azg:AZGPlayer", "simulations": 25, "root": ROOT})] + \
        [build_agent("random") for _ in range(3)]
    rec = play_game(g, players, 7)
    assert g.is_terminal() and not g.truncated
    assert rec.returns[0] == rec.returns.max()  # 25 simulations already beat random play
