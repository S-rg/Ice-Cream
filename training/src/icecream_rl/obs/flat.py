"""Flat 1D float vector observation view for MLPs, tabular, and linear models."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from icecream import (
    COPIES_PER_RANK,
    EMPTY,
    InfoSet,
    NUM_RANKS,
    N_PHASES,
    UNKNOWN,
    VALUES,
)
from icecream_rl.obs.registry import register_obs_view

MAX_PLAYERS = 4
MAX_SLOTS = 6
FLAT_OBS_DIM = 528


# Layout of the 528 floats (offsets are fixed by the checkpoint contract):
#   [0, 360)    known grid, MAX_PLAYERS x MAX_SLOTS one-hots of 15 classes
#               (0..12 rank, 13 UNKNOWN, 14 EMPTY; inactive slots are EMPTY)
#   [360, 456)  peeked_by, MAX_PLAYERS x MAX_SLOTS x MAX_PLAYERS
#   [456, 469)  discard counts / 4
#   [469, 483)  drawn card, 14 classes (0..12 rank, 13 NONE)
#   [483, 497)  discard top, 14 classes
#   [497, 506)  phase one-hot
#   [506, 528)  pile size, turn, stop called, turns left, unseen counts (13),
#               expected scores (4), player count
_GRID = 0
_PEEK = _GRID + MAX_PLAYERS * MAX_SLOTS * 15
_DISCARD = _PEEK + MAX_PLAYERS * MAX_SLOTS * MAX_PLAYERS
_DRAWN = _DISCARD + NUM_RANKS
_TOP = _DRAWN + 14
_PHASE = _TOP + 14
_SCALARS = _PHASE + N_PHASES
assert _SCALARS + 22 == FLAT_OBS_DIM

_RANKS = np.arange(NUM_RANKS, dtype=np.int8)
_VALUES_F64 = VALUES.astype(np.float64)


def _encode_batch_flat(infos: Sequence[InfoSet]) -> np.ndarray:
    """Encode a batch of InfoSets with array operations; one row per InfoSet."""
    b = len(infos)
    vec = np.zeros((b, FLAT_OBS_DIM), dtype=np.float32)

    known = np.full((b, MAX_PLAYERS, MAX_SLOTS), EMPTY, dtype=np.int8)
    peeked = np.zeros((b, MAX_PLAYERS, MAX_SLOTS, MAX_PLAYERS), dtype=bool)
    discard = np.empty((b, NUM_RANKS), dtype=np.int8)
    drawn = np.empty(b, dtype=np.int64)
    top = np.empty(b, dtype=np.int64)
    phase = np.empty(b, dtype=np.int64)
    players = np.empty(b, dtype=np.int64)
    scalars = np.zeros((b, 22), dtype=np.float64)

    for i, info in enumerate(infos):
        p, s = info.num_players, info.max_slots
        known[i, :p, :s] = info.known[:p, :s]
        peeked[i, :p, :s, :p] = info.peeked_by[:p, :s, :p]
        discard[i] = info.discard_counts
        drawn[i] = info.drawn
        top[i] = info.discard_top
        phase[i] = info.phase
        players[i] = p
        row = scalars[i]
        row[0] = float(info.draw_pile_size) / 52.0
        row[1] = float(info.turn) / 100.0
        row[2] = 1.0 if info.stop_caller is not None else 0.0
        row[3] = float(info.turns_left) / float(p) if info.turns_left is not None else 0.0
        row[21] = float(p) / 4.0

    rows = np.arange(b)
    drawn_ok = (drawn >= 0) & (drawn < NUM_RANKS)

    # Unseen counts and expected scores, batched versions of
    # InfoSet.unseen_counts / expected_score. The arithmetic (dtypes and
    # summation order) matches those methods so the floats are identical;
    # tests/test_flat_encoder.py checks this bit for bit.
    valid = (known >= 0) & (known < NUM_RANKS)
    seen = (known.reshape(b, -1, 1) == _RANKS).sum(axis=1)
    unseen = np.full((b, NUM_RANKS), COPIES_PER_RANK, dtype=np.int8) - discard
    unseen -= seen.astype(np.int8)
    unseen[rows[drawn_ok], drawn[drawn_ok]] -= 1
    unseen = np.maximum(unseen, 0)
    counts = unseen.astype(np.float32)
    total = counts.sum(axis=1, keepdims=True)
    dist = np.where(
        total <= 0,
        np.float32(1.0 / NUM_RANKS),
        counts / np.where(total <= 0, np.float32(1.0), total),
    ).astype(np.float32)
    exp_val = (dist * VALUES).sum(axis=1).astype(np.float64)  # [B]
    slot_vals = np.where(
        valid,
        _VALUES_F64[np.clip(known, 0, NUM_RANKS - 1)],
        np.where(known == UNKNOWN, exp_val[:, None, None], 0.0),
    )  # [B, P, S]; EMPTY / inactive slots contribute 0
    exp_scores = np.zeros((b, MAX_PLAYERS), dtype=np.float64)
    for s in range(MAX_SLOTS):  # left-to-right, as expected_score adds them
        exp_scores += slot_vals[:, :, s]
    active = np.arange(MAX_PLAYERS)[None, :] < players[:, None]
    scalars[:, 17:21] = np.where(active, exp_scores / 20.0, 0.0)

    # 1. Known grid
    cls = np.where(valid, known, np.where(known == EMPTY, 14, 13)).astype(np.int64)
    grid = vec[:, _GRID:_PEEK].reshape(b, MAX_PLAYERS * MAX_SLOTS, 15)
    grid[rows[:, None], np.arange(MAX_PLAYERS * MAX_SLOTS)[None, :], cls.reshape(b, -1)] = 1.0

    # 2. Peeked by
    vec[:, _PEEK:_DISCARD] = peeked.reshape(b, -1)

    # 3. Discard counts
    vec[:, _DISCARD:_DRAWN] = discard.astype(np.float32) / 4.0

    # 4-5. Drawn card and discard top (13 = NONE / out of range)
    for off, cards in ((_DRAWN, drawn), (_TOP, top)):
        idx = np.where((cards >= 0) & (cards < NUM_RANKS), cards, 13)
        vec[rows, off + idx] = 1.0

    # 6. Phase (an out-of-range phase leaves the block empty)
    ok = (phase >= 0) & (phase < N_PHASES)
    vec[rows[ok], _PHASE + phase[ok]] = 1.0

    # 7. Global scalars
    scalars[:, 4:17] = unseen.astype(np.float32) / 4.0
    vec[:, _SCALARS:] = scalars
    return vec


# Index of each (player, slot) cell's 15-wide block in the grid section.
_CELL_BASE = (np.arange(MAX_PLAYERS * MAX_SLOTS) * 15).reshape(MAX_PLAYERS, MAX_SLOTS)


def _encode_single_flat(info: InfoSet) -> np.ndarray:
    """One InfoSet. Fewer, smaller array operations than the batched path, since
    with one row the per-call numpy overhead dominates. Uses InfoSet's own
    (cached) helpers for the derived scalars."""
    vec = np.zeros(FLAT_OBS_DIM, dtype=np.float32)
    p, s = info.num_players, info.max_slots

    # 1. Known grid: inactive cells are EMPTY (class 14)
    known = info.known[:p, :s]
    cls = np.where((known >= 0) & (known < NUM_RANKS), known, np.where(known == EMPTY, 14, 13))
    cells = np.full((MAX_PLAYERS, MAX_SLOTS), 14, dtype=np.int64)
    cells[:p, :s] = cls
    vec[_GRID + _CELL_BASE.ravel() + cells.ravel()] = 1.0

    # 2. Peeked by
    peek = vec[_PEEK:_DISCARD].reshape(MAX_PLAYERS, MAX_SLOTS, MAX_PLAYERS)
    peek[:p, :s, :p] = info.peeked_by[:p, :s, :p]

    # 3. Discard counts
    vec[_DISCARD:_DRAWN] = info.discard_counts.astype(np.float32) / 4.0

    # 4-6. Drawn card, discard top, phase
    vec[_DRAWN + (int(info.drawn) if 0 <= info.drawn < NUM_RANKS else 13)] = 1.0
    vec[_TOP + (int(info.discard_top) if 0 <= info.discard_top < NUM_RANKS else 13)] = 1.0
    if 0 <= info.phase < N_PHASES:
        vec[_PHASE + int(info.phase)] = 1.0

    # 7. Global scalars
    o = _SCALARS
    vec[o] = float(info.draw_pile_size) / 52.0
    vec[o + 1] = float(info.turn) / 100.0
    vec[o + 2] = 1.0 if info.stop_caller is not None else 0.0
    vec[o + 3] = float(info.turns_left) / float(p) if info.turns_left is not None else 0.0
    vec[o + 4 : o + 17] = info._cached("unseen_counts", info._unseen_counts).astype(np.float32) / 4.0
    for rel in range(min(p, MAX_PLAYERS)):
        vec[o + 17 + rel] = info.expected_score(rel) / 20.0
    vec[o + 21] = float(p) / 4.0
    return vec


@register_obs_view("flat")
def view_flat(data: InfoSet | list[InfoSet]) -> np.ndarray:
    """Encode InfoSet into flat 1D float array of length 528 (or 2D [B, 528])."""
    if isinstance(data, list):
        return _encode_batch_flat(data)
    return _encode_single_flat(data)
