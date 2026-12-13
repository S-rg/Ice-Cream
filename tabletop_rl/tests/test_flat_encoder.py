"""The batched flat encoder must reproduce the original per-element encoder bit for bit.

CFR and tabular checkpoints key their tables by a hash of the flat observation
(``infoset_key``), and trained networks expect the same inputs, so any change in
the encoded floats silently invalidates them. ``_reference_flat`` is the
original element-by-element implementation, kept here as the oracle, together
with the original ``InfoSet`` helper arithmetic it relied on.
"""

from __future__ import annotations

import numpy as np
import pytest

from icecream import (
    COPIES_PER_RANK,
    EMPTY,
    N_PHASES,
    NUM_RANKS,
    UNKNOWN,
    VALUES,
    BatchGame,
    InfoSet,
    RuleConfig,
)
from icecream_rl.obs.flat import FLAT_OBS_DIM, view_flat

MAX_PLAYERS, MAX_SLOTS = 4, 4


def _ref_unseen(info: InfoSet) -> np.ndarray:
    counts = np.full(NUM_RANKS, COPIES_PER_RANK, dtype=np.int8) - info.discard_counts
    for r in range(NUM_RANKS):
        counts[r] -= int(np.sum(info.known == r))
    if 0 <= info.drawn < NUM_RANKS:
        counts[info.drawn] -= 1
    return np.maximum(counts, 0)


def _ref_expected_score(info: InfoSet, rel_player: int) -> float:
    counts = _ref_unseen(info).astype(np.float32)
    total = np.sum(counts)
    dist = np.full(NUM_RANKS, 1.0 / NUM_RANKS, dtype=np.float32) if total <= 0 else counts / total
    exp_val = float(np.sum(dist * VALUES))
    score = 0.0
    for slot in range(info.max_slots):
        card = info.known[rel_player, slot]
        if card == EMPTY:
            continue
        elif card == UNKNOWN:
            score += exp_val
        elif 0 <= card < NUM_RANKS:
            score += float(VALUES[card])
    if info.penalty_points is not None:  # full-hand wrong-match penalties
        score += float(info.penalty_points[rel_player])
    return score


def _reference_flat(info: InfoSet) -> np.ndarray:
    vec = np.zeros(FLAT_OBS_DIM, dtype=np.float32)
    offset = 0
    p_count, s_count = info.num_players, info.max_slots
    for rel_p in range(MAX_PLAYERS):
        for s in range(MAX_SLOTS):
            slot_off = offset + (rel_p * MAX_SLOTS + s) * 15
            if rel_p < p_count and s < s_count:
                card = info.known[rel_p, s]
                if card == UNKNOWN:
                    cls_idx = 13
                elif card == EMPTY:
                    cls_idx = 14
                elif 0 <= card < NUM_RANKS:
                    cls_idx = int(card)
                else:
                    cls_idx = 13
                vec[slot_off + cls_idx] = 1.0
            else:
                vec[slot_off + 14] = 1.0
    offset += MAX_PLAYERS * MAX_SLOTS * 15
    for rel_o in range(MAX_PLAYERS):
        for s in range(MAX_SLOTS):
            if rel_o < p_count and s < s_count:
                idx = offset + (rel_o * MAX_SLOTS + s) * 2
                if info.peeked_by[rel_o, s, 0]:
                    vec[idx] = 1.0
                if any(info.peeked_by[rel_o, s, v] for v in range(1, p_count)):
                    vec[idx + 1] = 1.0
    offset += MAX_PLAYERS * MAX_SLOTS * 2
    vec[offset : offset + 13] = info.discard_counts.astype(np.float32) / 4.0
    offset += 13
    vec[offset + (int(info.drawn) if 0 <= info.drawn < NUM_RANKS else 13)] = 1.0
    offset += 14
    vec[offset + (int(info.discard_top) if 0 <= info.discard_top < NUM_RANKS else 13)] = 1.0
    offset += 14
    if 0 <= info.phase < N_PHASES - 1:  # TERMINAL is not encoded
        vec[offset + int(info.phase)] = 1.0
    offset += N_PHASES - 1
    vec[offset] = float(info.draw_pile_size) / 52.0
    vec[offset + 1] = float(info.turn) / 100.0
    vec[offset + 2] = 1.0 if info.stop_caller is not None else 0.0
    vec[offset + 3] = (
        float(info.turns_left) / float(p_count) if info.turns_left is not None else 0.0
    )
    vec[offset + 4 : offset + 17] = _ref_unseen(info).astype(np.float32) / 4.0
    vec[offset + 17] = _ref_expected_score(info, 0) / 20.0
    for o in range(1, 4):
        if o < p_count:
            vec[offset + 17 + o] = _ref_expected_score(info, o) / 20.0
    vec[offset + 21] = float(p_count) / 4.0
    offset += 22
    if info.pending is not None:
        own_s, rel_opp, opp_s = info.pending
        vec[offset + own_s] = 1.0
        vec[offset + (rel_opp + 1) * MAX_SLOTS + opp_s] = 1.0
    return vec


RULESETS = {
    "2p": RuleConfig(),
    "3p": RuleConfig(num_players=3),
    "4p": RuleConfig(num_players=4),
    "4p_known_match": RuleConfig(num_players=4, blind_match=False),
    "tiny": RuleConfig(
        num_players=2, max_slots=2, initial_slots=2, initial_peeks=1,
        powers_enabled=False, matching_enabled=False, penalty_enabled=False, max_turns=4,
    ),
}


def _played_infosets(rules: RuleConfig, steps: int = 150) -> list[InfoSet]:
    bg = BatchGame(6, rules)
    bg.reset(np.arange(6) + 11)
    rng = np.random.default_rng(3)
    out: list[InfoSet] = []
    for _ in range(steps):
        out += bg.infosets()
        bg.step(np.array([rng.choice(np.flatnonzero(m)) for m in bg.legal_masks()]))
    return out


@pytest.mark.parametrize("name", list(RULESETS))
def test_flat_encoder_matches_reference_bit_for_bit(name):
    infos = _played_infosets(RULESETS[name])
    expected = np.stack([_reference_flat(i) for i in infos])
    assert view_flat(infos).tobytes() == expected.tobytes()
    assert np.stack([view_flat(i) for i in infos]).tobytes() == expected.tobytes()


@pytest.mark.parametrize("name", list(RULESETS))
def test_infoset_helpers_match_reference(name):
    for info in _played_infosets(RULESETS[name], steps=60):
        assert info.unseen_counts().tobytes() == _ref_unseen(info).tobytes()
        for o in range(info.num_players):
            assert info.expected_score(o) == _ref_expected_score(info, o)


def test_cached_helpers_return_independent_copies():
    info = _played_infosets(RuleConfig(), steps=1)[0]
    counts = info.unseen_counts()
    counts[:] = 0
    assert info.unseen_counts().sum() > 0
    dist = info.unseen_distribution()
    dist[:] = 0
    assert info.unseen_distribution().sum() > 0


def test_flat_encoder_rejects_hands_larger_than_four_slots():
    info = _played_infosets(RuleConfig(num_players=2, max_slots=6), steps=1)[0]
    with pytest.raises(ValueError, match="4 slots"):
        view_flat(info)
    with pytest.raises(ValueError, match="4 slots"):
        view_flat([info])
