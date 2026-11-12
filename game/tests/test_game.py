"""Comprehensive unit and invariant tests for the icecream game library."""

from __future__ import annotations

import sys
import numpy as np
import pytest

import icecream
from icecream import (
    ActionLayout,
    BatchGame,
    Determinizer,
    Game,
    HeuristicPlayer,
    InfoSet,
    Phase,
    RandomPlayer,
    RuleConfig,
    play_game,
)
from icecream._core.cards import EMPTY, NONE_CARD, NUM_RANKS, UNKNOWN
from icecream.oracle import privileged_state


def test_public_api_snapshot():
    expected_exports = set(icecream.__all__)
    for name in expected_exports:
        assert hasattr(icecream, name)


def test_game_no_ml_imports():
    """Verify that importing icecream package does not import torch or pyyaml."""
    # Check that icecream modules do not import torch or yaml
    for mod_name, mod in sys.modules.items():
        if mod_name.startswith("icecream.") and not mod_name.startswith("icecream_rl"):
            mod_dict = getattr(mod, "__dict__", {})
            assert "torch" not in mod_dict, f"Module {mod_name} imports torch!"
            assert "yaml" not in mod_dict, f"Module {mod_name} imports yaml!"


def test_action_layout_dimensions():
    # N=2, S=4 -> 38 actions
    layout_2p_4s = ActionLayout(2, 4)
    assert layout_2p_4s.total_actions == 38

    # N=2, S=6 -> 66 actions
    layout_2p_6s = ActionLayout(2, 6)
    assert layout_2p_6s.total_actions == 66

    # N=4, S=6 -> 150 actions
    layout_4p_6s = ActionLayout(4, 6)
    assert layout_4p_6s.total_actions == 150


def test_card_conservation_and_knowledge_consistency():
    """Run random games and verify card conservation and knowledge consistency at every step."""
    for seed in range(5):
        game = Game(RuleConfig(num_players=2, max_slots=4))
        game.reset(seed)
        rng = np.random.default_rng(seed)

        while not game.is_terminal:
            st = game.state
            # 1. Total cards conservation: grids + draw_pile + discard + drawn = 52
            grid_cards = [c for c in st.grids.flatten() if c != EMPTY]
            drawn_cards = [st.drawn] if st.drawn != NONE_CARD else []
            total_cards = (
                len(grid_cards)
                + len(st.draw_pile)
                + len(st.discard)
                + len(drawn_cards)
            )
            assert total_cards == 52, f"Card conservation violated: {total_cards} != 52"

            # 2. Knowledge consistency: known[v, o, s] == grids[o, s] unless UNKNOWN or EMPTY
            n, s = 2, 4
            for v in range(n):
                for o in range(n):
                    for slot in range(s):
                        k = st.known[v, o, slot]
                        g = st.grids[o, slot]
                        if k == EMPTY:
                            assert g == EMPTY
                        elif k != UNKNOWN:
                            assert k == g, f"Knowledge mismatch: known={k} != grid={g}"

            # Step legal action
            mask = game.legal_mask()
            assert np.any(mask), "Must have at least one legal action"
            action = int(rng.choice(np.flatnonzero(mask)))
            game.step(action)


def test_infoset_leakage():
    """Assert InfoSet for seat i is unchanged when unseen cards are permuted."""
    game = Game(RuleConfig(num_players=2, max_slots=4))
    game.reset(42)

    info_before = game.infoset(seat=0)

    # Permute cards in opponent's grid that seat 0 does NOT know
    st = game.state
    unknown_opp_slots = [
        s for s in range(4) if st.known[0, 1, s] == UNKNOWN and st.grids[1, s] != EMPTY
    ]
    if len(unknown_opp_slots) >= 2:
        s1, s2 = unknown_opp_slots[0], unknown_opp_slots[1]
        st.grids[1, s1], st.grids[1, s2] = st.grids[1, s2], st.grids[1, s1]

    info_after = game.infoset(seat=0)

    assert np.array_equal(info_before.known, info_after.known)
    assert np.array_equal(info_before.peeked_by, info_after.peeked_by)
    assert np.array_equal(info_before.discard_counts, info_after.discard_counts)
    assert info_before.drawn == info_after.drawn
    assert info_before.discard_top == info_after.discard_top


def test_determinizer_validity():
    """Verify Determinizer samples consistent hidden worlds."""
    game = Game(RuleConfig(num_players=2, max_slots=4))
    game.reset(123)

    info = game.infoset(0)
    det = Determinizer(info, game.rules)
    samples = det.sample(n=5, rng=np.random.default_rng(999))

    assert len(samples) == 5
    for s_game in samples:
        st = s_game.state
        # Assert seat 0 known cards match
        for slot in range(4):
            if info.known[0, slot] != UNKNOWN:
                assert st.grids[0, slot] == info.known[0, slot]
            if info.known[1, slot] != UNKNOWN:
                assert st.grids[1, slot] == info.known[1, slot]
        # Assert card conservation
        grid_cards = [c for c in st.grids.flatten() if c != EMPTY]
        drawn_cards = [st.drawn] if st.drawn != NONE_CARD else []
        total = (
            len(grid_cards) + len(st.draw_pile) + len(st.discard) + len(drawn_cards)
        )
        assert total == 52


def test_determinism_and_replay():
    """Verify that exact seed and actions produce exact identical games."""
    rules = RuleConfig(num_players=2, max_slots=4)
    res1 = play_game([RandomPlayer(1), RandomPlayer(2)], rules=rules, seed=42)
    res2 = play_game([RandomPlayer(1), RandomPlayer(2)], rules=rules, seed=42)

    assert np.array_equal(res1.scores, res2.scores)
    assert res1.winner == res2.winner
    assert res1.actions == res2.actions
    assert len(res1.events) == len(res2.events)


def test_batch_game_equivalence():
    """Verify BatchGame produces identical results to Game."""
    rules = RuleConfig(num_players=2, max_slots=4)
    batch = BatchGame(n=3, rules=rules, auto_reset=False)
    seeds = np.array([10, 20, 30])
    batch.reset(seeds)

    individual_games = [Game(rules) for _ in range(3)]
    for i, g in enumerate(individual_games):
        g.reset(int(seeds[i]))

    for _ in range(20):
        masks_b = batch.legal_masks()
        for i, g in enumerate(individual_games):
            assert np.array_equal(masks_b[i], g.legal_mask())

        actions = np.zeros(3, dtype=np.int32)
        for i, g in enumerate(individual_games):
            legal = np.flatnonzero(g.legal_mask())
            actions[i] = legal[0]

        step_b = batch.step(actions)
        for i, g in enumerate(individual_games):
            res_g = g.step(actions[i])
            assert step_b.dones[i] == res_g.done


def test_heuristic_beats_random():
    """Verify HeuristicPlayer consistently outperforms RandomPlayer."""
    rules = RuleConfig(num_players=2, max_slots=4)
    h_wins = 0
    r_wins = 0
    n_games = 30

    for s in range(n_games):
        # Even games: Heuristic is seat 0
        res = play_game([HeuristicPlayer(), RandomPlayer()], rules=rules, seed=s)
        if res.scores[0] < res.scores[1]:
            h_wins += 1
        elif res.scores[1] < res.scores[0]:
            r_wins += 1

    assert h_wins > r_wins
    assert h_wins >= 20  # Expect clear superiority
