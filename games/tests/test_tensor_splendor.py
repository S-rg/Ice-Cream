"""The batched-tensor Splendor agrees with the Python rules move for move."""

import numpy as np
import pytest
import torch

from tabletop_games.splendor import Splendor
from tabletop_games.splendor.game import NUM_ACTIONS


def _random_games(n, count, seed, max_rounds=100, reward="win"):
    games = []
    for i in range(count):
        g = Splendor(n, max_rounds=max_rounds, reward=reward)
        g.reset(seed * 1000 + i)
        games.append(g)
    return games


@pytest.mark.parametrize("n,max_rounds,reward", [(2, 100, "win"), (3, 100, "win"), (4, 100, "win"), (2, 12, "win"),
                                                  (4, 6, "win"), (3, 100, "rank_points"), (4, 100, "rank_points"),
                                                  (4, 6, "rank_points")])
def test_tensor_game_matches_python_rules(n, max_rounds, reward):
    # Short games (max_rounds) end truncated, as draws.
    games = _random_games(n, 64, n, max_rounds, reward)
    tg = games[0].tensor_game()
    st = tg.from_games(games, "cpu")
    rng = np.random.default_rng(n)
    for _ in range(2000):
        if all(g.is_terminal() for g in games):
            break
        mask = tg.legal_mask(st).numpy()
        obs = tg.observation(st).numpy()
        for i, g in enumerate(games):
            assert np.array_equal(mask[i], g.legal_mask()), i
            if not g.is_terminal():
                assert np.allclose(obs[i], g.observation(g.current_player()), atol=1e-6), i
        acts = [int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in mask]
        movers = [g.current_player() for g in games]
        ended = [g.is_terminal() for g in games]
        for g, a in zip(games, acts):
            if not g.is_terminal():
                g.step(a)
        st, reward, done = tg.step(st, torch.tensor(acts))
        ref = tg.from_games(games, "cpu")
        for k in ref:
            if k in ("decks",):  # rows past the deck's length are not kept in step
                continue
            assert torch.equal(st[k], ref[k]), k
        for t in range(3):
            live = torch.arange(st["decks"].shape[-1])[None, :] < ref["deck_len"][:, t:t + 1]
            assert torch.equal(st["decks"][:, t][live], ref["decks"][:, t][live])
        want = [0.0 if e or not g.is_terminal() else float(g.returns()[m])
                for e, g, m in zip(ended, games, movers)]
        assert np.allclose(reward.numpy(), want)
        assert done.tolist() == [g.is_terminal() for g in games]
        assert np.allclose(tg.returns(st).numpy(), np.stack([g.returns() for g in games]))
    assert all(g.is_terminal() for g in games)
    assert not tg.legal_mask(st).any()


@pytest.mark.parametrize("n", [2, 4])
def test_init_deals_like_reset(n):
    tg = Splendor(n).tensor_game()
    st = tg.init(256, "cpu", torch.Generator().manual_seed(0))
    g = Splendor(n)
    g.reset(0)
    ref = tg.from_games([g], "cpu")
    for k in ("bank", "tokens", "bonuses", "points", "reserved", "deck_len", "player", "phase", "turns"):
        assert torch.equal(st[k], ref[k].expand_as(st[k])), k
    assert ((st["nobles"] >= 0).sum(1) == n + 1).all()
    for t, size in enumerate((40, 30, 20)):  # every card of the tier is on the board or in the deck, once
        cards = torch.cat([st["board"][:, t], st["decks"][:, t, :size - 4]], 1).sort(1).values
        assert torch.equal(cards, cards[:1].expand_as(cards)) and cards.unique().numel() == size
    assert not torch.equal(st["board"][0], st["board"][1])  # games are dealt differently
    obs, mask = tg.observation(st), tg.legal_mask(st)
    assert obs.shape == (256, *tg.obs_shape) and mask.shape == (256, NUM_ACTIONS)


def test_determinize_hides_only_what_the_mover_cannot_see():
    games = _random_games(3, 32, 7)
    rng = np.random.default_rng(0)
    for g in games:  # play until someone has reserved from a deck
        while not g.is_terminal() and not any(h for q in range(3) for _, h in g.reserved[q]):
            m = g.legal_mask()
            pick = [a for a in (42, 43, 44) if m[a]]
            g.step(pick[0] if pick and rng.random() < 0.3 else int(rng.choice(np.flatnonzero(m))))
    tg = games[0].tensor_game()
    st = tg.from_games(games, "cpu")
    d = tg.determinize(st, torch.Generator().manual_seed(1))
    # The mover's view, legal moves, and everything public are unchanged.
    assert torch.equal(tg.observation(d), tg.observation(st))
    assert torch.equal(tg.legal_mask(d), tg.legal_mask(st))
    for k in st:
        if k not in ("decks", "reserved"):
            assert torch.equal(d[k], st[k]), k
    # The unseen cards of each tier are the same set, reordered.
    changed = False
    for i, g in enumerate(games):
        p = g.current_player() if not g.is_terminal() else 0
        for t in range(3):
            def unseen(state):
                cards = state["decks"][i, t, :state["deck_len"][i, t]].tolist()
                for q in range(3):
                    for j in range(3):
                        c = int(state["reserved"][i, q, j])
                        if q != p and state["hidden"][i, q, j] and c >= 0 and g.cards[c].tier == t:
                            cards.append(c)
                return cards
            a, b = unseen(st), unseen(d)
            assert sorted(a) == sorted(b)
            changed |= a != b
        mine = st["reserved"][i, p]
        assert torch.equal(d["reserved"][i, p], mine)  # the mover's own reserved cards stay
    assert changed


def _discarding_position():
    """Player 0 holds 10 tokens and takes 3 more, so must discard: the same player moves again."""
    g = Splendor(2)
    g.reset(0)
    g.tokens[0] = [2, 2, 2, 2, 2, 0]
    g.bank = [2, 2, 2, 2, 2, 5]
    return g


def test_search_keeps_the_view_when_the_same_player_moves_again():
    from tabletop_rl.search import batched

    g = _discarding_position()
    tg = g.tensor_game()
    model = batched.GameModel(tg, lambda obs, mask: (torch.zeros(mask.shape), torch.zeros(mask.shape[0])))
    st = tg.from_games([g, g], "cpu")
    _, discount, _, _, new = model.recurrent(st, torch.tensor([0, 0]))  # take white, blue, green: 13 tokens
    assert (new["player"] == 0).all() and (new["phase"] == 1).all()
    assert discount.tolist() == [1.0, 1.0]
    for _ in range(3):  # three discards; the last ends the turn
        new2 = new
        _, discount, _, _, new = model.recurrent(new, torch.tensor([61, 61]))
    assert (new2["player"] == 0).all() and (new["player"] == 1).all()
    assert discount.tolist() == [-1.0, -1.0]


SMALL_NET = {"encoder": {"type": "mlp", "hidden": [32]}}


def test_alphazero_tensor_search_trains_on_splendor():
    from tabletop_rl.algos.registry import build_trainer

    tr = build_trainer({"name": "alphazero", "tensor_search": True, "selection": "gumbel", "simulations": 8,
                        "num_envs": 32, "rollout_steps": 16, "min_replay": 64, "batch_size": 32},
                       Splendor, seed=0, device="cpu", model=SMALL_NET)
    for step in range(1, 31):  # records arrive when games end, after ~100 moves
        metrics = tr.train_step()
        if "policy_loss" in metrics:
            break
    assert "policy_loss" in metrics and tr.total_steps == step * 32 * 16
    records, _ = tr.tensor_selfplay.play(32 * 150)
    assert records
    for obs, mask, pi, z in records:
        assert abs(pi.sum() - 1) < 1e-4 and not pi[~mask].any()
        assert z[0] == -z[1] and z[0] in (-1.0, 0.0, 1.0)


def test_tensor_selfplay_deals_each_game_afresh():
    from tabletop_rl.algos.registry import build_trainer

    tr = build_trainer({"name": "alphazero", "tensor_search": True, "simulations": 2, "num_envs": 8},
                       Splendor, seed=0, device="cpu", model=SMALL_NET)
    shard = tr.tensor_selfplay.shards[0]
    boards = {tuple(shard.state["board"][i].flatten().tolist()) for i in range(8)}
    assert len(boards) == 8  # each game has its own deal
    assert not torch.equal(shard._init()["board"], shard.fresh["board"])  # and so has each restart


def test_fp16_inference_copy_of_an_mlp_runs():
    # flatten_batch used to turn fp16 observations back into float32, which broke fp16 MLP copies on a GPU.
    from tabletop_rl.algos.registry import build_trainer
    from tabletop_rl.nn import inference

    tr = build_trainer({"name": "alphazero", "tensor_search": True, "simulations": 2, "num_envs": 4},
                       Splendor, seed=0, device="cpu", model=SMALL_NET)
    tg = tr.tensor_selfplay.shards[0].game
    obs = tg.observation(tg.init(4, "cpu"))
    half = inference.inference_copy(tr.model, torch.device("cpu"), half=True)
    with torch.no_grad():
        out = half(inference.as_input(obs, half), None, tg.legal_mask(tg.init(4, "cpu")))
    assert torch.isfinite(out.logits.float()).all()


def test_alphazero_tensor_search_trains_on_four_player_splendor():
    import functools

    from tabletop_rl.algos.registry import build_trainer

    four = functools.partial(Splendor, num_players=4)
    tr = build_trainer({"name": "alphazero", "tensor_search": True, "selection": "gumbel", "simulations": 8,
                        "num_envs": 32, "rollout_steps": 32, "min_replay": 64, "batch_size": 32},
                       four, seed=0, device="cpu", model=SMALL_NET)
    assert tr.tensor_selfplay.shards[0].vector
    for _ in range(20):  # a 4-player game is ~200 moves
        metrics = tr.train_step()
        if "policy_loss" in metrics:
            break
    assert "policy_loss" in metrics and {"p0_return", "p3_return"} <= set(metrics)
    records, _ = tr.tensor_selfplay.play(32 * 250)
    assert records
    for obs, mask, pi, z in records:
        assert z.shape == (4,) and abs(float(z.sum())) < 1e-5  # zero sum, every seat
        assert abs(pi.sum() - 1) < 1e-4 and not pi[~mask].any()
