"""Explicit-chance mode: every card leaving the deck is a chance node."""

from collections import Counter

import numpy as np
import pytest

from icecream import EMPTY, NONE_CARD, NUM_RANKS, Game, RuleConfig

FULL = RuleConfig(num_players=3)
TINY = RuleConfig(num_players=2, max_slots=1, initial_slots=1, initial_peeks=1, powers_enabled=False,
                  matching_enabled=True, match_self=False, penalty_enabled=False, max_turns=1)


def _cards(g: Game) -> Counter:
    st = g.state
    c = Counter(int(x) for x in st.grids.ravel() if x != EMPTY)
    c.update(int(x) for x in st.discard)
    c.update(int(x) for x in st.draw_pile)
    if st.drawn != NONE_CARD:
        c[int(st.drawn)] += 1
    return c


def _play(g: Game, rng: np.random.Generator) -> tuple[int, int]:
    chance = steps = 0
    while not g.is_terminal:
        if g.is_chance_node:
            outcomes = g.chance_outcomes()
            ranks, probs = zip(*outcomes)
            assert abs(sum(probs) - 1.0) < 1e-12
            g.apply_chance(int(rng.choice(ranks, p=probs)))
            chance += 1
        else:
            g.step(int(rng.choice(np.flatnonzero(g.legal_mask()))))
            steps += 1
        assert sum(_cards(g).values()) == 52 or g.is_chance_node
    return chance, steps


@pytest.mark.parametrize("rules", [FULL, RuleConfig(num_players=2, max_turns=200), TINY])
def test_random_games_conserve_the_deck_and_finish(rules):
    rng = np.random.default_rng(0)
    for seed in range(20):
        g = Game(rules, explicit_chance=True)
        g.reset(seed)
        assert g.is_chance_node and (g.state.grids == EMPTY).all()
        chance, _ = _play(g, rng)
        assert chance >= rules.num_players * rules.initial_slots
        assert _cards(g) == Counter({r: 4 for r in range(NUM_RANKS)})


def test_deal_then_peek_and_chance_probabilities_track_the_pile():
    g = Game(TINY, explicit_chance=True)
    g.reset(0)
    assert g.chance_outcomes() == [(r, 4 / 52) for r in range(NUM_RANKS)]
    g.apply_chance(5)
    assert dict(g.chance_outcomes())[5] == pytest.approx(3 / 51)
    assert g.state.known[0, 0, 0] == -1  # peeks wait for the whole deal
    g.apply_chance(7)
    assert not g.is_chance_node
    assert g.state.known[0, 0, 0] == 5 and g.state.known[1, 1, 0] == 7
    assert g.state.known[0, 1, 0] == -1
    with pytest.raises(RuntimeError):
        g.apply_chance(1)
    g.step(g.layout.encode_draw())
    assert g.is_chance_node
    with pytest.raises(RuntimeError, match="apply_chance"):
        g.step(0)
    c = g.copy()
    c.apply_chance(12)
    assert g.is_chance_node and c.state.drawn == 12


def test_default_mode_has_no_chance_nodes():
    g = Game(FULL)
    g.reset(3)
    assert not g.is_chance_node
    while not g.is_terminal:
        assert not g.is_chance_node
        g.step(int(np.flatnonzero(g.legal_mask())[0]))
