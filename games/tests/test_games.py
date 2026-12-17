"""Every game follows the protocol and its rules; the adapters wrap OpenSpiel and PettingZoo."""

import numpy as np
import pytest

from tabletop_rl.core import CHANCE, VecGame, capabilities_of, make, resolve_chance
from tabletop_rl.core.checks import check_game
from tabletop_games.connect_four import ConnectFour
from tabletop_games.kuhn_poker import KuhnPoker
from tabletop_games.leduc_poker import LeducPoker
from tabletop_games.tictactoe import TicTacToe

GAMES = [
    ("tictactoe", {}),
    ("connect_four", {}),
    ("kuhn_poker", {}),
    ("kuhn_poker", {"num_players": 3}),
    ("leduc_poker", {}),
    ("piles", {"num_players": 3}),
    ("remember", {}),
    ("splendor", {}),
    ("splendor", {"num_players": 4}),
]


@pytest.mark.parametrize("name,kw", GAMES)
def test_conformance(name, kw):
    check_game(lambda: make(name, **kw), episodes=30)


def test_capabilities_detected():
    caps = capabilities_of(KuhnPoker())
    assert {"clone", "explicit_chance", "determinize", "infostate_key", "state_observation"} <= caps
    assert "explicit_chance" not in capabilities_of(TicTacToe())


def test_tictactoe_win():
    g = TicTacToe()
    for a in [0, 3, 1, 4, 2]:
        g.step(a)
    assert g.is_terminal() and list(g.returns()) == [1.0, -1.0]


def test_connect_four_vertical():
    g = ConnectFour()
    for a in [0, 1, 0, 1, 0, 1, 0]:
        g.step(a)
    assert g.is_terminal() and g.returns()[0] == 1.0


def _expected_value(game, policy):
    """Exact expected returns under ``policy(game) -> probs`` by enumeration."""
    if game.is_terminal():
        return game.returns()
    if game.current_player() == CHANCE:
        return sum(p * _expected_value(_child(game, o, chance=True), policy) for o, p in game.chance_outcomes())
    probs = policy(game)
    return sum(probs[a] * _expected_value(_child(game, a), policy) for a in np.flatnonzero(probs > 0))


def _child(g, a, chance=False):
    c = g.clone()
    c.apply_chance(a) if chance else c.step(a)
    return c


def test_kuhn_zero_sum_and_values():
    v = _expected_value(KuhnPoker(), lambda g: g.legal_mask() / g.legal_mask().sum())
    assert abs(v.sum()) < 1e-9
    # Kuhn: the known Nash strategy for player 1 (alpha = 0) against a best response gives -1/18
    # for player 0; here we only check the always-bet profile, whose value is exactly 0 by symmetry.
    v2 = _expected_value(KuhnPoker(), lambda g: np.array([0.0, 1.0]))
    assert abs(v2[0]) < 1e-9


def test_leduc_rules():
    g = LeducPoker()
    g.apply_chance(0)  # J
    g.apply_chance(4)  # K
    assert not g.legal_mask()[0]  # cannot fold facing no bet
    g.step(2)
    g.step(0)  # player 1 folds
    assert g.is_terminal() and list(g.returns()) == [1.0, -1.0]
    g = LeducPoker()
    g.apply_chance(0)
    g.apply_chance(4)
    g.step(1); g.step(1)
    assert g.current_player() == CHANCE
    g.apply_chance(1)  # public J pairs player 0
    g.step(2); g.step(1)
    assert g.is_terminal() and list(g.returns()) == [5.0, -5.0]


def test_vec_game_auto_reset():
    v = VecGame(lambda: make("kuhn_poker"), num_envs=4, seed=1)
    finished = 0
    for _ in range(50):
        masks = v.legal_masks()
        acts = np.array([np.flatnonzero(m)[0] for m in masks])
        out = v.step(acts)
        finished += len(out.returns)
        assert (v.current_players() >= 0).all()
    assert finished > 0


def test_openspiel_adapter():
    pytest.importorskip("pyspiel")
    check_game(lambda: make("openspiel:kuhn_poker"), episodes=10)
    check_game(lambda: make("openspiel:tic_tac_toe"), episodes=5)


def test_pettingzoo_adapter():
    pytest.importorskip("pettingzoo")
    from pettingzoo.classic import connect_four_v3, leduc_holdem_v4

    from tabletop_games.pettingzoo_env import PettingZooGame
    from tabletop_rl.algos import build_trainer
    from tabletop_rl.arena import evaluate

    c4 = lambda: PettingZooGame(connect_four_v3.env)  # noqa: E731
    assert c4().spec.obs_space.shape == (2, 6, 7)  # channels-first for the cnn encoder
    for mk in (c4, lambda: PettingZooGame(leduc_holdem_v4.env)):
        check_game(mk, episodes=5)
        tr = build_trainer({"name": "ppo", "num_envs": 4, "rollout_steps": 8}, mk, seed=0)
        tr.train_step()
        evaluate(mk, [tr.eval_agents()[0], "random"], deals=2)
