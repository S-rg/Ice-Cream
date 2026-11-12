"""Regressions for game-engine bugs found in the second audit."""

from __future__ import annotations

import numpy as np

from icecream import Determinizer, Game, HeuristicPlayer, RuleConfig
from icecream._core.cards import COPIES_PER_RANK, EMPTY, NONE_CARD, NUM_RANKS
from icecream._core.phases import Phase
from icecream.adapters.pettingzoo import IceCreamPettingZooEnv

KING = 12


def _total_cards(st) -> int:
    grid = int(np.sum(st.grids != EMPTY))
    drawn = 1 if st.drawn != NONE_CARD else 0
    return grid + len(st.draw_pile) + len(st.discard) + drawn


def _play_turn(g: Game) -> None:
    """DRAW then DISCARD, then resolve any power/react prompts with the first legal action."""
    actor = g.state.turn_actor
    g.step(g.layout.encode_draw())
    g.step(g.layout.encode_discard())
    while not g.is_terminal and (g.state.turn_actor == actor and g.state.phase != Phase.TURN_START
                                 or g.state.phase == Phase.REACT):
        g.step(int(np.flatnonzero(g.legal_mask())[0]))


def test_stop_gives_every_opponent_a_final_turn():
    for n in (2, 3, 4):
        g = Game(RuleConfig(num_players=n, stop_enabled=True))
        g.reset(42)
        caller = g.current_player
        res = g.step(g.layout.encode_stop())
        assert not res.done, f"{n}p: STOP ended the game before opponents moved"
        played = []
        while not g.is_terminal:
            assert g.state.phase in (Phase.TURN_START, Phase.REACT)
            played.append(g.state.turn_actor)
            _play_turn(g)
        others = [(caller + k) % n for k in range(1, n)]
        assert played == others


def test_draw_from_exhausted_deck_ends_game_without_sentinel():
    g = Game(RuleConfig(num_players=2))
    g.reset(42)
    g.state.draw_pile.clear()
    g.state.discard[:] = g.state.discard[-1:]  # at most the top card is left
    jacks_before = int(g.state.discard_counts[10])
    res = g.step(g.layout.encode_draw())
    assert res.done and g.is_terminal
    assert "deck_exhausted" in [e.event_type for e in res.events]
    assert NONE_CARD not in g.state.grids
    assert int(g.state.discard_counts[10]) == jacks_before


def test_determinizer_conserves_all_cards():
    g = Game(RuleConfig(num_players=2, max_slots=4))
    g.reset(42)
    for _ in range(12):
        if g.is_terminal:
            break
        _play_turn(g)
    assert len(g.state.discard) > 1
    info = g.infoset(g.current_player)
    for sample in Determinizer(info, g.rules).sample(5, rng=np.random.default_rng(0)):
        s = sample.state
        assert _total_cards(s) == _total_cards(g.state) == NUM_RANKS * COPIES_PER_RANK
        assert s.discard[-1] == info.discard_top
        counts = np.bincount(np.asarray(s.discard, dtype=np.int64), minlength=NUM_RANKS)
        assert np.array_equal(counts, info.discard_counts)


def test_heuristic_swap_skips_empty_own_slot():
    rules = RuleConfig(num_players=2, max_slots=4)
    g = Game(rules)
    g.reset(7)
    st = g.state
    me = st.current
    st.grids[me] = [EMPTY, KING, KING, KING]
    st.known[me, me] = [EMPTY, KING, KING, KING]
    st.known[:, me, 0] = EMPTY
    for phase in (Phase.POWER_SWAP_BLIND, Phase.POWER_Q_SELECT):
        st.phase = phase
        mask = g.legal_mask()
        bot = HeuristicPlayer(seed=0)
        bot.reset(me, rules, 0)
        # A random fallback would pick some legal action too, so check the
        # bot never needs it: run it under many seeds and it stays the same.
        picks = set()
        for seed in range(20):
            bot.rng = np.random.default_rng(seed)
            picks.add(bot.act(g.infoset(me), mask))
        assert len(picks) == 1
        act = picks.pop()
        assert mask[act]


def test_pettingzoo_aec_loop_terminates():
    env = IceCreamPettingZooEnv(RuleConfig(num_players=3))
    env.reset(seed=3)
    for steps in range(20_000):
        if not env.agents:
            break
        obs, reward, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
        else:
            env.step(int(np.flatnonzero(obs["action_mask"])[0]))
    assert not env.agents, "AEC loop did not finish"
    assert steps < 20_000
