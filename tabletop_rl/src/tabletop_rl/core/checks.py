"""``check_game``: a conformance check to run on a new Game implementation."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from tabletop_rl.core.game import CHANCE, TERMINAL, Game, capabilities_of


def check_game(make_game: Callable[[], Game], episodes: int = 20, seed: int = 0,
               max_steps: Optional[int] = 10_000) -> None:
    """Play random games and assert the protocol holds. Raises AssertionError on a violation."""
    rng = np.random.default_rng(seed)
    game = make_game()
    spec = game.spec
    caps = capabilities_of(game)
    assert spec.num_players >= 1 and spec.num_actions >= 1
    for ep in range(episodes):
        game.reset(int(rng.integers(0, 2**31 - 1)))
        steps = 0
        while not game.is_terminal():
            p = game.current_player()
            if p == CHANCE:
                assert "explicit_chance" in caps, "CHANCE returned but chance_outcomes() is not implemented"
                outs = game.chance_outcomes()
                total = sum(pr for _, pr in outs)
                assert abs(total - 1.0) < 1e-6, f"chance probabilities sum to {total}"
                game.apply_chance(outs[int(rng.integers(len(outs)))][0])
                continue
            assert 0 <= p < spec.num_players, f"bad current_player {p}"
            mask = game.legal_mask()
            assert mask.dtype == bool and mask.shape == (spec.num_actions,), "legal_mask must be bool[num_actions]"
            assert mask.any(), "no legal action at a decision node"
            for q in range(spec.num_players):
                obs = game.observation(q)
                assert spec.obs_space.contains(obs), f"observation({q}) does not match obs_space"
            if "state_observation" in caps and spec.privileged_space is not None:
                assert spec.privileged_space.contains(game.state_observation())
            if "infostate_key" in caps:
                hash(game.infostate_key(p))
            a = int(rng.choice(np.flatnonzero(mask)))
            if "clone" in caps:
                twin = game.clone()
                twin.step(a)
                assert game.current_player() == p, "stepping a clone changed the original"
            if "determinize" in caps:
                d = game.determinize(p, rng)
                assert d.current_player() == p, "determinize changed whose turn it is"
                assert np.array_equal(d.legal_mask(), mask), "determinize changed the legal actions"
                if "infostate_key" in caps:
                    assert d.infostate_key(p) == game.infostate_key(p), "determinize is not consistent with the player's information"
            game.step(a)
            steps += 1
            if max_steps is not None:
                assert steps <= max_steps, "game did not end"
        assert game.current_player() == TERMINAL
        r = game.returns()
        assert np.asarray(r).shape == (spec.num_players,), "returns() must have one value per player"
