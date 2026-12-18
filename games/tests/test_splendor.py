"""Splendor's rules: tokens, reserving, buying with bonuses and gold, discards, nobles, the end of the game."""

import numpy as np
import pytest

from tabletop_games.splendor import Splendor
from tabletop_games.splendor.cards import CARDS, GOLD, NOBLES
from tabletop_games.splendor.game import (
    BUY_BOARD, BUY_RESERVED, DISCARD, DISCARDING, CHOOSING_NOBLE, MAIN, PASS, NOBLE, RESERVE_BOARD,
    RESERVE_DECK, TAKE1, TAKE2, TAKE3, TAKE_DOUBLE,
)


def test_card_set_is_balanced_across_colours():
    assert [sum(c.tier == t for c in CARDS) for t in range(3)] == [40, 30, 20]
    for t in range(3):
        per_colour = [sorted((c.points, sum(c.cost)) for c in CARDS if c.tier == t and c.bonus == k) for k in range(5)]
        assert all(p == per_colour[0] for p in per_colour)
    assert len(NOBLES) == 10


@pytest.mark.parametrize("n,gems", [(2, 4), (3, 5), (4, 7)])
def test_setup(n, gems):
    g = Splendor(n)
    g.reset(1)
    assert g.bank == [gems] * 5 + [5]
    assert sum(p >= 0 for p in g.noble_slots) == n + 1
    assert all(c >= 0 for row in g.board for c in row)
    assert [len(d) for d in g.decks] == [36, 26, 16]


def test_take_double_needs_four():
    g = Splendor(2)
    g.step(TAKE_DOUBLE + 0)  # player 0 takes 2 white: bank 2 white left
    assert g.tokens[0][0] == 2 and g.bank[0] == 2
    assert not g.legal_mask()[TAKE_DOUBLE + 0]


def test_fewer_colours_allow_smaller_takes():
    g = Splendor(2)
    g.bank = [0, 0, 0, 3, 3, 5]
    m = g.legal_mask()
    assert not m[TAKE3:TAKE2].any() and m[TAKE2:TAKE1].sum() == 1
    g.bank = [0, 0, 0, 0, 3, 5]
    m = g.legal_mask()
    assert not m[TAKE2:TAKE1].any() and m[TAKE1 + 4]


def test_reserve_gives_gold_and_hides_deck_cards():
    g = Splendor(2)
    g.reset(3)
    top = g.decks[2][-1]
    g.step(RESERVE_DECK + 2)
    assert g.tokens[0][GOLD] == 1 and g.reserved[0] == [(top, True)]
    # player 1 sees only that a tier-3 card is reserved
    assert str(top) not in g.infostate_key(1).split("#")[-2]
    assert not np.array_equal(g.observation(1), g._view(1, reveal=True))
    g.step(TAKE3)
    g.step(RESERVE_BOARD)
    g.step(TAKE3)
    g.step(RESERVE_BOARD)
    g.step(TAKE3)
    assert not g.legal_mask()[RESERVE_BOARD:BUY_BOARD].any()  # three reserved


def test_buy_uses_bonuses_then_gems_then_gold():
    g = Splendor(2)
    g.reset(0)
    card = g.board[0][0]
    cost = CARDS[card].cost
    g.bonuses[0] = [1 if cost[k] else 0 for k in range(5)]
    need = [max(0, cost[k] - g.bonuses[0][k]) for k in range(5)]
    short = next(k for k in range(5) if need[k])
    g.tokens[0] = list(need) + [1]
    g.tokens[0][short] -= 1  # one gem short, covered by gold
    bank_before = list(g.bank)
    assert g.legal_mask()[BUY_BOARD]
    g.step(BUY_BOARD)
    assert g.tokens[0] == [0] * 6
    assert g.bank[GOLD] == bank_before[GOLD] + 1
    assert card in g.bought[0] and g.board[0][0] != card
    assert g.points[0] == CARDS[card].points


def test_buy_reserved():
    g = Splendor(2)
    g.reset(0)
    card = g.board[2][0]
    g.step(RESERVE_BOARD + 8)
    g.step(TAKE3)
    g.tokens[0] = list(CARDS[card].cost) + [1]
    assert g.legal_mask()[BUY_RESERVED]
    g.step(BUY_RESERVED)
    assert g.reserved[0] == [] and g.points[0] == CARDS[card].points and g.tokens[0][GOLD] == 1


def test_discard_down_to_ten():
    g = Splendor(2)
    g.tokens[0] = [2, 2, 2, 2, 1, 0]
    g.step(TAKE3)  # white, blue, green -> 12 tokens
    assert g.phase == DISCARDING and g.current_player() == 0
    assert set(g.legal_actions()) == {DISCARD + k for k in range(5)}
    g.step(DISCARD + 4)
    g.step(DISCARD + 0)
    assert g.phase == MAIN and g.current_player() == 1 and sum(g.tokens[0]) == 10


def test_noble_choice_when_several_qualify():
    g = Splendor(2)
    g.reset(0)
    g.bonuses[0] = [4] * 5
    card = g.board[0][0]
    g.tokens[0] = [0] * 6
    g.bonuses[0][CARDS[card].bonus] -= 1  # buying the card completes every noble
    g.bonuses[0] = [max(b, c) for b, c in zip(g.bonuses[0], CARDS[card].cost)]
    g.step(BUY_BOARD)
    assert g.phase == CHOOSING_NOBLE
    slots = [a - NOBLE for a in g.legal_actions()]
    assert len(slots) == 3
    g.step(NOBLE + slots[1])
    assert g.noble_slots[slots[1]] == -1 and g.points[0] == CARDS[card].points + 3
    assert g.current_player() == 1


def test_final_round_and_tiebreak():
    g = Splendor(3)
    g.points = [14, 0, 0]
    g.bought = [[0] * 5, [], []]
    g.points[0] = 15
    g.step(TAKE3)  # player 0 ends a turn at 15
    assert g.final_round and not g.is_terminal()
    g.points[1] = 15
    g.bought[1] = [0] * 4  # fewer cards: wins the tie
    g.step(TAKE3)
    g.step(TAKE3)
    assert g.is_terminal() and g.winners() == [1]
    r = g.returns()
    assert r[1] == 1.0 and np.allclose(r[[0, 2]], -0.5) and abs(r.sum()) < 1e-6


def test_shared_win_and_truncation():
    g = Splendor(2, max_rounds=1)
    g.step(TAKE3)
    g.step(TAKE3)
    assert g.is_terminal() and g.truncated and list(g.returns()) == [0.0, 0.0]
    g = Splendor(2)
    g.points = [15, 15]
    g.step(TAKE3)
    g.step(TAKE3)
    assert g.winners() == [0, 1] and list(g.returns()) == [0.0, 0.0]


def test_pass_only_when_stuck():
    g = Splendor(2)
    assert not g.legal_mask()[PASS]
    g.bank = [0, 0, 0, 0, 0, 0]
    g.reserved[0] = [(0, False)] * 3
    g.decks = [[], [], []]
    g.board = [[-1] * 4 for _ in range(3)]
    assert list(g.legal_actions()) == [PASS]


def test_determinize_keeps_own_cards_and_public_state():
    g = Splendor(2)
    g.reset(5)
    g.step(RESERVE_DECK + 0)
    mine = g.reserved[0][0][0]
    g.step(RESERVE_DECK + 1)  # player 1's card is hidden from player 0
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(20):
        d = g.determinize(0, rng)
        assert d.reserved[0][0] == (mine, True)
        assert d.board == g.board and d.infostate_key(0) == g.infostate_key(0)
        assert CARDS[d.reserved[1][0][0]].tier == 1
        seen.add(d.reserved[1][0][0])
    assert len(seen) > 1


def test_clone_is_independent():
    g = Splendor(2)
    g.reset(2)
    c = g.clone()
    c.step(TAKE3)
    assert g.tokens[0] == [0] * 6 and g.current_player() == 0


def test_single_move_check_agrees_with_the_mask():
    for n in (2, 3, 4):
        for seed in range(15):
            g = Splendor(n)
            g.reset(seed)
            rng = np.random.default_rng(seed)
            while not g.is_terminal():
                m = g.legal_mask()
                assert [g._is_legal(a) for a in range(len(m))] == m.tolist()
                g.step(int(rng.choice(np.flatnonzero(m))))
            assert not any(g._is_legal(a) for a in range(len(g.legal_mask())))


def _with_hidden_reserves(n=3, seed=0):
    g = Splendor(n)
    g.reset(seed)
    rng = np.random.default_rng(seed)
    while not g.is_terminal() and sum(h for q in range(n) for _, h in g.reserved[q]) < 3:
        m = g.legal_mask()
        deck = [a for a in range(RESERVE_DECK, RESERVE_DECK + 3) if m[a]]
        g.step(deck[0] if deck and rng.random() < 0.4 else int(rng.choice(np.flatnonzero(m))))
    return g


def test_determinize_redraws_only_unseen_cards():
    g = _with_hidden_reserves()
    p = g.current_player()
    before = g.clone()

    def unseen(x, t):
        cards = list(x.decks[t])
        cards += [c for q in range(x.n) if q != p for c, h in x.reserved[q] if h and x.cards[c].tier == t]
        return sorted(cards)

    changed = False
    for seed in range(20):
        d = g.determinize(p, np.random.default_rng(seed))
        assert np.array_equal(d.observation(p), g.observation(p))
        assert np.array_equal(d.legal_mask(), g.legal_mask())
        assert d.reserved[p] == g.reserved[p]
        assert [len(x) for x in d.decks] == [len(x) for x in g.decks]
        for t in range(3):
            assert unseen(d, t) == unseen(g, t)
        changed |= d.reserved != g.reserved
    assert changed
    assert g.decks == before.decks and g.reserved == before.reserved  # the real game is untouched


def test_determinized_draws_cover_the_deck():
    g = Splendor(2)
    g.reset(3)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        d = g.determinize(0, rng)
        d.step(RESERVE_DECK)  # reserve the top of tier 1's deck: a random unseen card
        seen.add(d.reserved[0][0][0])
    assert seen == set(g.decks[0])
    top = g.decks[0][-1]
    g.step(RESERVE_DECK)  # the real game still draws its own top card
    assert g.reserved[0][0][0] == top


def test_rank_points_reward():
    from tabletop_games.splendor.game import rank_points

    pts, cards = np.array([16.0, 12.0, 12.0, 5.0]), np.array([14.0, 10.0, 10.0, 6.0])
    r = rank_points(pts, cards, 15, 0.75)
    # Places 1, 2-3 shared, 4: rank scores 1, 0, 0, -1; points over the mean of 11.25, over 15.
    assert np.allclose(r, 0.75 * np.array([1, 0, 0, -1]) + 0.25 * (pts - 11.25) / 15)
    assert abs(r.sum()) < 1e-9 and r.argmax() == 0
    # Ties on points go to fewer cards, as the winner is decided.
    r = rank_points(np.array([15.0, 15.0, 3.0, 3.0]), np.array([12.0, 11.0, 4.0, 4.0]), 15, 0.75)
    assert r[1] > r[0] > r[2] == r[3]
    # A better place outweighs any points margin: a narrow winner beats a runner-up far ahead of the rest.
    r = rank_points(np.array([15.0, 14.0, 0.0, 0.0]), np.array([20.0, 9.0, 0.0, 0.0]), 15, 0.75)
    assert r[0] > r[1]


def test_rank_points_games_play_and_score():
    g = Splendor(4, reward="rank_points")
    rng = np.random.default_rng(0)
    g.reset(3)
    while not g.is_terminal():
        g.step(int(rng.choice(np.flatnonzero(g.legal_mask()))))
    r = g.returns()
    assert abs(r.sum()) < 1e-5 and set(np.flatnonzero(r == r.max())) == set(g.winners())
    assert g.spec.spec_hash() == Splendor(4).spec.spec_hash()  # checkpoints play under either reward
    with pytest.raises(ValueError):
        Splendor(4, reward="points")
