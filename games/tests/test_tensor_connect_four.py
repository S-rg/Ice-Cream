"""The batched-tensor Connect Four and the GPU search and self-play built on it.

The search itself was checked against DeepMind's mctx on identical inputs (same visit counts and actions,
weights within float32 rounding, Gumbel and PUCT, 8-100 simulations); mctx needs JAX, so that check is not
repeated here."""

import numpy as np
import pytest
import torch

from tabletop_games.connect_four import ConnectFour
from tabletop_rl.algos.registry import build_trainer
from tabletop_rl.search import batched

SMALL_NET = {"encoder": {"type": "cnn", "channels": 8, "res_blocks": 1}}


def test_tensor_game_matches_python_rules():
    tg = ConnectFour().tensor_game()
    rng = np.random.default_rng(0)
    games = [ConnectFour() for _ in range(200)]
    st = tg.init(len(games), "cpu")
    for _ in range(43):
        acts = []
        for g in games:
            m = g.legal_mask()
            acts.append(int(rng.choice(np.flatnonzero(m))) if m.any() else 0)
        ended = [g.is_terminal() for g in games]
        for g, a in zip(games, acts):
            if not g.is_terminal():
                g.step(a)
        st, reward, done = tg.step(st, torch.tensor(acts))
        ref = tg.from_games(games, "cpu")
        for k in st:
            assert torch.equal(st[k], ref[k]), k
        win_now = [not e and g.winner is not None for e, g in zip(ended, games)]
        assert reward.tolist() == [float(w) for w in win_now]
        assert done.tolist() == [g.is_terminal() for g in games]
        obs, mask = tg.observation(st).numpy(), tg.legal_mask(st).numpy()
        for i, g in enumerate(games):
            assert np.array_equal(mask[i], g.legal_mask())
            if not g.is_terminal():
                assert np.array_equal(obs[i], g.observation(g.current_player()))
    assert all(g.is_terminal() for g in games)


def _position(moves):
    g = ConnectFour()
    for a in moves:
        g.step(a)
    return g


@pytest.mark.parametrize("policy", ["gumbel", "puct"])
def test_search_takes_the_winning_move(policy):
    tg = ConnectFour().tensor_game()
    model = batched.GameModel(tg, lambda obs, mask: (torch.zeros(mask.shape), torch.zeros(mask.shape[0])))
    st = tg.from_games([_position([0, 6, 1, 6, 2, 5])] * 16, "cpu")  # three in a row for the player to move
    if policy == "gumbel":
        out = batched.gumbel_muzero_policy(model, st, 32)
        assert (out.action == 3).all()
    else:
        out = batched.muzero_policy(model, st, 64, dirichlet_alpha=None)
        assert (out.visit_counts.argmax(-1) == 3).all()
    assert (out.action_weights.argmax(-1) == 3).all()


def test_puct_search_blocks_a_threat():
    tg = ConnectFour().tensor_game()
    model = batched.GameModel(tg, lambda obs, mask: (torch.zeros(mask.shape), torch.zeros(mask.shape[0])))
    st = tg.from_games([_position([6, 0, 6, 1, 5, 2])] * 8, "cpu")  # the opponent threatens column 3
    out = batched.muzero_policy(model, st, 200, dirichlet_alpha=None)
    assert (out.visit_counts.argmax(-1) == 3).all()


def test_considered_visits_sequence_matches_mctx():
    # Values from mctx's own seq_halving tests.
    assert batched.get_sequence_of_considered_visits(1, 3) == (0, 1, 2)
    assert batched.get_sequence_of_considered_visits(4, 11) == (0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4)


@pytest.mark.parametrize("selection", ["gumbel", "puct"])
def test_alphazero_tensor_search_trains(selection):
    tr = build_trainer({"name": "alphazero", "tensor_search": True, "selection": selection, "simulations": 8,
                        "num_envs": 32, "rollout_steps": 4, "min_replay": 64, "batch_size": 32},
                       ConnectFour, seed=0, device="cpu", model=SMALL_NET)
    for _ in range(12):
        metrics = tr.train_step()
    assert tr.total_steps == 12 * 32 * 4
    assert len(tr.replay) > 0 and "policy_loss" in metrics and "p0_return" in metrics


def test_tensor_selfplay_records_have_each_movers_result():
    tr = build_trainer({"name": "alphazero", "tensor_search": True, "selection": "gumbel", "simulations": 4,
                        "num_envs": 16}, ConnectFour, seed=0, device="cpu", model=SMALL_NET)
    records, decisions = tr.tensor_selfplay.play(16 * 60)  # every game has ended at least once
    assert decisions == 16 * 60 and records
    # Records come a whole game at a time; a game starts on an empty board.
    games, cur = [], []
    for rec in records:
        if not rec[0][:2].any() and cur:
            games.append(cur)
            cur = []
        cur.append(rec)
    games.append(cur)
    for game in games:
        zs = [float(r[3][0]) for r in game]
        assert zs[-1] in (1.0, 0.0)  # the last mover won, or it was a draw
        assert all(a == -b for a, b in zip(zs, zs[1:]))  # results alternate with the mover
        for obs, mask, pi, _ in game:
            assert abs(pi.sum() - 1) < 1e-4 and not pi[~mask].any()


def test_tensor_search_refuses_what_it_cannot_play():
    with pytest.raises(ValueError, match="num_workers"):
        build_trainer({"name": "alphazero", "tensor_search": True, "num_workers": 2}, ConnectFour, seed=0,
                      device="cpu", model=SMALL_NET)
    with pytest.raises(ValueError, match="uct"):
        build_trainer({"name": "alphazero", "tensor_search": True, "selection": "uct"}, ConnectFour, seed=0,
                      device="cpu", model=SMALL_NET)
