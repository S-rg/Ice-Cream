"""Unit tests for replay recording, saving, loading, and deterministic reconstruction."""

from __future__ import annotations

import os
import tempfile
import numpy as np
import pytest

from icecream import (
    HeuristicPlayer,
    RandomPlayer,
    RuleConfig,
    SavedGame,
    load_replay,
    play_game,
    record_game,
    reconstruct_frames,
    save_replay,
)
from icecream._core.cards import card_to_str


def test_record_and_reconstruct_consistency():
    """Verify that record_game produces valid frames and matches reconstruct_frames."""
    rules = RuleConfig(num_players=2, max_slots=4)
    seed = 1234
    players = [HeuristicPlayer(), RandomPlayer()]

    saved = record_game(players, rules=rules, seed=seed, title="Test Match")

    assert saved.seed == seed
    assert len(saved.actions) > 0
    assert len(saved.frames) == len(saved.actions) + 1  # initial frame + 1 per action
    assert saved.metadata["num_players"] == 2
    assert "winner" in saved.metadata

    # Reconstruct frames independently from rules, seed, actions
    reconstructed = reconstruct_frames(rules, seed, saved.actions)
    assert len(reconstructed) == len(saved.frames)

    for f_orig, f_recon in zip(saved.frames, reconstructed):
        assert f_orig.step == f_recon.step
        assert f_orig.turn == f_recon.turn
        assert f_orig.phase == f_recon.phase
        assert f_orig.current_player == f_recon.current_player
        assert f_orig.action == f_recon.action
        assert f_orig.grids == f_recon.grids
        assert f_orig.known == f_recon.known
        assert f_orig.scores == f_recon.scores


def test_save_and_load_json_roundtrip():
    """Verify that saving to JSON and loading back reproduces exact game data."""
    rules = RuleConfig(num_players=3, max_slots=4)
    seed = 777
    players = [HeuristicPlayer(), RandomPlayer(), HeuristicPlayer()]

    saved = record_game(players, rules=rules, seed=seed, title="3-Player Showdown")

    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = os.path.join(tmpdir, "test_game.json")
        save_replay(saved, json_path)

        assert os.path.exists(json_path)

        loaded = load_replay(json_path)
        assert loaded.version == saved.version
        assert loaded.seed == saved.seed
        assert loaded.rules.num_players == 3
        assert loaded.actions == saved.actions
        assert len(loaded.frames) == len(saved.frames)

        # Check last frame matches
        last_orig = saved.frames[-1]
        last_loaded = loaded.frames[-1]
        assert last_loaded.step == last_orig.step
        assert last_loaded.scores == last_orig.scores
        assert last_loaded.grids == last_orig.grids


def test_load_replay_reconstructs_when_frames_omitted():
    """Verify SavedGame.from_dict reconstructs frames if 'frames' key is missing."""
    rules = RuleConfig(num_players=2, max_slots=4)
    res = play_game([HeuristicPlayer(), RandomPlayer()], rules=rules, seed=42)

    compact_dict = {
        "version": "1.0",
        "metadata": {"title": "Compact Game"},
        "rules": {
            "num_players": 2,
            "max_slots": 4,
        },
        "seed": 42,
        "actions": res.actions,
    }

    saved = SavedGame.from_dict(compact_dict)
    assert len(saved.frames) == len(res.actions) + 1
    assert saved.frames[-1].is_terminal


def test_game_result_to_saved_game():
    """Verify GameResult.to_saved_game() method."""
    rules = RuleConfig(num_players=2, max_slots=4)
    seed = 99
    res = play_game([RandomPlayer(), HeuristicPlayer()], rules=rules, seed=seed)

    saved = res.to_saved_game(player_names=["Bot Alpha", "Bot Beta"])
    assert saved.seed == seed
    assert saved.player_names == ["Bot Alpha", "Bot Beta"]
    assert saved.metadata["winner"] == res.winner
    assert len(saved.frames) == len(res.actions) + 1
