"""A wrong match on a full hand draws a penalty card and adds its value to the score."""

from __future__ import annotations

import numpy as np
import pytest

from icecream import Determinizer, Game, RuleConfig
from icecream._core.cards import EMPTY, NONE_CARD, card_value
from icecream._core.phases import Phase


def _to_wrong_match(game: Game, rng: np.random.Generator, want_full: bool = True) -> int:
    """Play random moves until the current seat can make a wrong match; return its slot."""
    st = game.state
    while not game.is_terminal:
        if game.is_chance_node:
            outs = game.chance_outcomes()
            game.apply_chance(outs[int(rng.integers(len(outs)))][0])
            continue
        mask = game.legal_mask()
        if st.phase == Phase.REACT:
            curr = st.current
            full = not np.any(st.grids[curr] == EMPTY)
            if full == want_full:
                for slot in range(game.rules.max_slots):
                    a = game.layout.encode_match(slot)
                    if mask[a] and st.grids[curr, slot] != st.last_discard:
                        return slot
            game.step(game.layout.encode_pass())
            continue
        game.step(int(rng.choice(np.flatnonzero(mask))))
    raise AssertionError("game ended before a wrong match was possible")


def _total_cards(st) -> int:
    return (
        int(np.sum(st.grids != EMPTY)) + len(st.draw_pile) + len(st.discard)
        + (1 if st.drawn != NONE_CARD else 0)
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_wrong_match_on_full_hand_costs_the_drawn_card(explicit):
    rng = np.random.default_rng(1)
    g = Game(RuleConfig(), explicit_chance=explicit)
    g.reset(seed=3)
    slot = _to_wrong_match(g, rng)
    st = g.state
    curr, top = st.current, st.discard[-1]
    grid_before = st.grids.copy()
    pile_before = list(st.draw_pile)

    events = list(g.step(g.layout.encode_match(slot)).events)
    if explicit:
        assert g.is_chance_node
        rank = pile_before[0]
        events += g.apply_chance(rank)
    else:
        rank = pile_before[-1]  # the deck deals from the end

    pen = [e for e in events if e.event_type == "penalty_points"]
    assert len(pen) == 1 and pen[0].player == curr and pen[0].rank == rank
    assert int(st.penalty_points[curr]) == card_value(rank)
    np.testing.assert_array_equal(st.grids, grid_before)  # hand untouched
    assert st.discard[0] == rank and st.discard[-1] == top  # bottom, target stays on top
    assert _total_cards(st) == 52
    assert int(st.discard_counts.sum()) == len(st.discard)

    hand = sum(card_value(c) for c in st.grids[curr])
    assert g.returns()[curr] == pytest.approx(hand + card_value(rank))
    for viewer in range(g.rules.num_players):
        info = g.infoset(viewer)
        rel = (curr - viewer) % g.rules.num_players
        assert int(info.penalty_points[rel]) == card_value(rank)


def test_wrong_match_with_an_empty_slot_still_fills_it():
    rng = np.random.default_rng(0)
    g = Game(RuleConfig())
    g.reset(seed=3)
    slot = _to_wrong_match(g, rng)
    st = g.state
    curr = st.current
    hole = next(s for s in range(g.rules.max_slots) if s != slot)
    st.grids[curr, hole] = EMPTY  # as if a card had been matched away
    st.known[:, curr, hole] = EMPTY
    events = g.step(g.layout.encode_match(slot)).events
    assert any(e.event_type == "penalty_card" and e.slot == hole for e in events)
    assert st.grids[curr, hole] != EMPTY
    assert int(st.penalty_points[curr]) == 0


def test_penalty_is_skipped_when_no_card_can_be_drawn():
    rng = np.random.default_rng(2)
    g = Game(RuleConfig())
    g.reset(seed=5)
    slot = _to_wrong_match(g, rng)
    st = g.state
    st.draw_pile = []
    st.discard = st.discard[-1:]  # nothing left to reshuffle
    st.discard_counts[:] = 0
    st.discard_counts[st.discard[0]] = 1
    curr = st.current
    events = g.step(g.layout.encode_match(slot)).events
    assert any(e.event_type == "penalty_skipped" for e in events)
    assert int(st.penalty_points[curr]) == 0


def test_penalty_points_survive_copy_and_determinization():
    rng = np.random.default_rng(4)
    g = Game(RuleConfig())
    g.reset(seed=8)
    slot = _to_wrong_match(g, rng)
    curr = g.state.current
    g.step(g.layout.encode_match(slot))
    pts = g.state.penalty_points.copy()

    np.testing.assert_array_equal(g.copy().state.penalty_points, pts)
    viewer = (curr + 1) % g.rules.num_players
    info = g.infoset(viewer)
    for world in Determinizer(info, g.rules).sample(3, rng=np.random.default_rng(0)):
        np.testing.assert_array_equal(world.state.penalty_points, pts)
