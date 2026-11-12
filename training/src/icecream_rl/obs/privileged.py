"""Privileged observation view extracting ground truth from icecream.oracle."""

from __future__ import annotations

import numpy as np
import torch
from icecream import EMPTY, Game, NUM_RANKS, card_value
from icecream.oracle import privileged_state
from icecream_rl.obs.registry import register_obs_view

PRIV_DIM = 244
# Bump whenever the layout changes; checkpoints record it. 1 = 364 floats
# padded to 4 players x 6 slots; 2 = 244 floats at 4 x 4.
PRIV_OBS_VERSION = 2
MAX_PLAYERS = 4
MAX_SLOTS = 4


def encode_privileged_state(game: Game, seat: int | None = None) -> np.ndarray:
    """Encode ground-truth game state into a 244-dim float vector for the critic.

    With ``seat`` the players are listed relative to it (``seat`` first, then
    the following seats in turn order), matching the ego-centric observation
    the policy sees. Without it they are in absolute seat order.
    """
    priv = privileged_state(game)
    vec = np.zeros(PRIV_DIM, dtype=np.float32)

    grids = priv["grids"]
    p_count, s_count = grids.shape
    if p_count > MAX_PLAYERS or s_count > MAX_SLOTS:
        raise ValueError(
            f"The privileged critic input holds at most {MAX_PLAYERS} players x "
            f"{MAX_SLOTS} slots; this game has {p_count} x {s_count}"
        )
    penalty = priv["penalty_points"]
    if seat is not None:
        order = [(int(seat) + r) % p_count for r in range(p_count)]
        grids = grids[order]
        penalty = penalty[order]

    # 1. Grids one-hot: MAX_PLAYERS * MAX_SLOTS * 14 (224 floats)
    # 0..12: rank, 13: EMPTY
    offset = 0
    for p in range(MAX_PLAYERS):
        for s in range(MAX_SLOTS):
            idx = int(offset + (p * MAX_SLOTS + s) * 14)
            if p < p_count and s < s_count:
                c = grids[p, s]
                if c == EMPTY:
                    vec[idx + 13] = 1.0
                elif 0 <= c < NUM_RANKS:
                    vec[idx + int(c)] = 1.0
                else:
                    vec[idx + 13] = 1.0
            else:
                vec[idx + 13] = 1.0
    offset += MAX_PLAYERS * MAX_SLOTS * 14  # 224

    # 2. Card values: MAX_PLAYERS * MAX_SLOTS (16 floats)
    for p in range(MAX_PLAYERS):
        for s in range(MAX_SLOTS):
            if p < p_count and s < s_count:
                vec[offset + p * MAX_SLOTS + s] = (
                    float(card_value(grids[p, s])) / 12.0
                )
    offset += MAX_PLAYERS * MAX_SLOTS  # 16

    # 3. True player scores: MAX_PLAYERS (4 floats)
    for p in range(MAX_PLAYERS):
        if p < p_count:
            tot = sum(card_value(grids[p, s]) for s in range(s_count)) + int(penalty[p])
            vec[offset + p] = float(tot) / 20.0
    offset += MAX_PLAYERS  # 4

    return vec


def extract_belief_targets(game: Game, seat: int) -> np.ndarray:
    """Extract true ranks for slots unknown to `seat`.

    Returns int64 array [P, S] where known or empty slots are marked -100
    (standard PyTorch ignore_index for CrossEntropyLoss).
    """
    priv = privileged_state(game)
    grids = priv["grids"]
    known = priv["known"]
    p_count, s_count = grids.shape

    targets = np.full((p_count, s_count), -100, dtype=np.int64)
    for rel_p in range(p_count):
        abs_p = (seat + rel_p) % p_count
        for s in range(s_count):
            k = known[seat, abs_p, s]
            g = grids[abs_p, s]
            # Supervise only unknown, non-empty slots
            if k == -1 and g != EMPTY and 0 <= g < NUM_RANKS:
                targets[rel_p, s] = g
    return targets


@register_obs_view("privileged")
def view_privileged(game: Game | list[Game]) -> np.ndarray:
    """Privileged view for training critic."""
    if isinstance(game, list):
        return np.stack([encode_privileged_state(g) for g in game], axis=0)
    return encode_privileged_state(game)
