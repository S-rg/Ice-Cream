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
        # Seeded: with mctx's default value_scale (0.1) the root's Gumbel noise can, rarely, outweigh even a win.
        out = batched.gumbel_muzero_policy(model, st, 32, generator=torch.Generator().manual_seed(0))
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


def _net_for(tr):
    from tabletop_rl.algos.tensor_selfplay import _Shard

    return _Shard._net.__get__(type("S", (), {"model": tr.model.eval(), "amp": False, "fast": False})())


def test_eval_cache_gives_the_same_search():
    tr = build_trainer({"name": "alphazero"}, ConnectFour, seed=0, device="cpu", model=SMALL_NET)
    tg = ConnectFour().tensor_game()
    net = _net_for(tr)
    rng = np.random.default_rng(1)
    games = []
    for _ in range(24):  # a few repeated positions, so the cache has something to find
        g = ConnectFour()
        for _ in range(int(rng.integers(0, 3))):
            g.step(int(rng.integers(0, 7)))
        games.append(g)
    st = tg.from_games(games, "cpu")
    gumbel = torch.as_tensor(rng.gumbel(size=(24, 7)), dtype=torch.float32)
    plain = batched.BatchedSearch(batched.GameModel(tg, net), 24, 16, "gumbel").run(st, gumbel=gumbel)
    cache = batched.EvalCache(12, 7, "cpu")
    cached = batched.BatchedSearch(batched.GameModel(tg, net, cache), 24, 16, "gumbel").run(st, gumbel=gumbel)
    assert torch.equal(plain.visit_counts, cached.visit_counts) and torch.equal(plain.action, cached.action)
    assert torch.allclose(plain.action_weights, cached.action_weights, atol=1e-5)
    assert cache.hit_rate() > 0.2


def test_state_key_tells_positions_apart():
    tg = ConnectFour().tensor_game()
    a, b = _position([0, 1]), _position([1, 0])  # the same stones in different places
    keys = tg.state_key(tg.from_games([a, b, _position([0, 1]), ConnectFour()], "cpu"))
    assert keys[0] == keys[2] and len(set(keys[:2].tolist() + keys[3:].tolist())) == 3


def test_mirror_symmetry_matches_the_mirrored_game():
    g, m = _position([0, 1, 2]), _position([6, 5, 4])
    obs, mask, pi = (torch.as_tensor(g.observation(g.current_player()))[None], torch.as_tensor(g.legal_mask())[None],
                     torch.arange(7.0)[None])
    o, k, p = ConnectFour().training_symmetries()[0](obs, mask, pi)
    assert torch.equal(o[0], torch.as_tensor(m.observation(m.current_player()))) and p[0].tolist() == list(range(6, -1, -1))


def test_selfplay_split_over_devices_and_augmented_training():
    tr = build_trainer({"name": "alphazero", "tensor_search": True, "selection": "gumbel", "simulations": 4,
                        "num_envs": 10, "rollout_steps": 4, "min_replay": 16, "batch_size": 16,
                        "selfplay_devices": ["cpu", "cpu"], "symmetry_augment": True, "eval_cache": 10},
                       ConnectFour, seed=0, device="cpu", model=SMALL_NET)
    sp = tr.tensor_selfplay
    assert [s.num_games for s in sp.shards] == [5, 5] and len(sp.replicas) == 2  # an inference copy per shard
    for _ in range(10):
        metrics = tr.train_step()
    assert tr.total_steps == 10 * 10 * 4 and "policy_loss" in metrics and "eval_cache_hit_rate" in metrics


def _random_bn_stats(model):
    with torch.no_grad():  # so folding has something to fold (fresh batch norms are the identity)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)


def _outputs(model, obs, mask):
    from tabletop_rl.nn import inference

    with torch.no_grad():
        x = inference.as_input(obs, model) if not any(p.requires_grad for p in model.parameters()) else obs
        out = model(x, None, mask)
    return out.logits.float(), out.values.float()


def test_inference_copy_computes_the_same_network():
    from tabletop_rl.nn import inference

    tr = build_trainer({"name": "alphazero"}, ConnectFour, seed=0, device="cpu",
                       model={"encoder": {"type": "cnn", "channels": 16, "res_blocks": 2}})
    _random_bn_stats(tr.model)
    tr.model.eval()
    fast = inference.inference_copy(tr.model, "cpu")
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fast.modules())
    assert all(p.is_contiguous(memory_format=torch.channels_last) for p in fast.parameters() if p.dim() == 4)
    tg = ConnectFour().tensor_game()
    st = tg.from_games([_position([3, 3, 2]), _position([0, 1, 2, 3, 4]), ConnectFour()], "cpu")
    obs, mask = tg.observation(st), tg.legal_mask(st)
    for a, b in zip(_outputs(tr.model, obs, mask), _outputs(fast, obs, mask)):
        assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


def test_inference_copies_follow_the_trainers_weights():
    from tabletop_rl.algos.tensor_selfplay import TensorSelfPlay

    tr = build_trainer({"name": "alphazero"}, ConnectFour, seed=0, device="cpu", model=SMALL_NET)
    sp = TensorSelfPlay(ConnectFour().tensor_game(), tr.model, tr.precision, 4, 2, {"policy": "gumbel"}, None, 0.0,
                        0, torch.device("cpu"), 0, devices=["cpu"])
    copy_ = sp.replicas[0]
    weights = [p.data_ptr() for p in copy_.parameters()]
    _random_bn_stats(tr.model)
    with torch.no_grad():
        for p in tr.model.parameters():
            p.add_(0.1)
    sp._sync_weights()
    assert [p.data_ptr() for p in copy_.parameters()] == weights  # refreshed in place
    tg = ConnectFour().tensor_game()
    st = tg.from_games([_position([3, 4]), ConnectFour()], "cpu")
    tr.model.eval()
    for a, b in zip(_outputs(tr.model, tg.observation(st), tg.legal_mask(st)),
                    _outputs(copy_, tg.observation(st), tg.legal_mask(st))):
        assert torch.allclose(a, b, atol=1e-4)


def test_plain_inference_shares_the_trainers_network():
    from tabletop_rl.algos.tensor_selfplay import TensorSelfPlay

    tr = build_trainer({"name": "alphazero"}, ConnectFour, seed=0, device="cpu", model=SMALL_NET)
    sp = TensorSelfPlay(ConnectFour().tensor_game(), tr.model, tr.precision, 4, 2, {"policy": "gumbel"}, None, 0.0,
                        0, torch.device("cpu"), 0, devices=["cpu"], fast_inference=False)
    assert sp.replicas == [] and sp.shards[0].model is tr.model
