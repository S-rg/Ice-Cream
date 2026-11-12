"""Regressions for the third audit pass (token action spaces, ratings, arena, rule bots)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from icecream import Game, RuleConfig
from icecream_rl.agents.rule_based import CardCountingAgent, HeuristicRLAgent
from icecream_rl.algos.seat_base import action_space_mismatch, check_action_space
from icecream_rl.arena.arena import MatchResult
from icecream_rl.league.ratings import PlackettLuceRatings
from icecream_rl.models.registry import build_model

TOKEN_MODELS = ["relational_gnn", "deepsets_gru", "slot_transformer_gru"]


@pytest.mark.parametrize("name", TOKEN_MODELS)
def test_token_models_fit_default_rules(name):
    """Token models size logits per observation; a 4x6 capacity fits a 2x4 game."""
    m = build_model({"name": name, "d_model": 16, "d_rnn": 16})
    check_action_space([m], RuleConfig(), "policy")
    check_action_space([m], RuleConfig(num_players=4, max_slots=6, initial_slots=4), "policy")


@pytest.mark.parametrize("name", TOKEN_MODELS)
def test_token_models_reject_too_small_capacity(name):
    m = build_model({"name": name, "d_model": 16, "d_rnn": 16, "max_players": 2})
    err = action_space_mismatch(m, RuleConfig(num_players=3))
    assert err is not None and "capacity" in err


def test_flat_models_still_need_an_exact_match():
    m = build_model({"name": "flat_mlp", "hidden_dim": 8})  # built for 2 players
    with pytest.raises(ValueError, match="action space"):
        check_action_space([m], RuleConfig(num_players=3), "policy")


def test_mappo_trains_a_token_model_under_default_rules():
    from icecream_rl.algos.mappo import MAPPOTrainer

    torch.manual_seed(0)
    model = build_model({"name": "deepsets_gru", "d_model": 16, "d_rnn": 16})
    trainer = MAPPOTrainer(model, num_envs=2, rollout_steps=8)
    stats = trainer.train_step()
    assert all(np.isfinite(v) for v in stats.values() if isinstance(v, float))


@pytest.mark.parametrize("mu", [1e5, -1e5])
def test_plackett_luce_survives_extreme_ratings(mu):
    r = PlackettLuceRatings()
    r.get("a").mu = mu
    r.get("b").mu = 0.0
    r.update(["a", "b"], [0, 1])  # used to raise OverflowError / ZeroDivisionError
    assert np.isfinite(r.get("a").mu) and np.isfinite(r.get("b").mu)


def test_plackett_luce_update_is_unchanged_by_the_shift():
    """Shifting by max(mu) is exact: ordinary updates must match the unshifted formula."""
    import math

    r = PlackettLuceRatings()
    r.update(["a", "b", "c"], [0, 1, 1])
    # Recompute the winner's mean shift by hand with the original exponentials.
    sig2 = [r.sigma**2 + r.tau**2] * 3
    c = math.sqrt(sum(s + r.beta**2 for s in sig2))
    e = [math.exp(r.mu / c)] * 3
    ranks = [0, 1, 1]
    sum_q = [sum(e[i] for i in range(3) if ranks[i] >= ranks[q]) for q in range(3)]
    p = e[0] / sum_q[0]
    expected = r.mu + (1.0 - p) * sig2[0] / c
    assert r.get("a").mu == pytest.approx(expected)


def test_a_winrate_counts_draws_as_half():
    res = MatchResult("a", "b", n_games=200, a_wins=1, b_wins=9, draws=90,
                      a_mean_score=0.0, b_mean_score=0.0, n_deals=100)
    assert res.a_winrate == pytest.approx((1 + 45) / 100)
    all_draws = MatchResult("a", "b", 20, 0, 0, 10, 0.0, 0.0, 10)
    assert all_draws.a_winrate == 0.5


@pytest.mark.parametrize("cls", [CardCountingAgent, HeuristicRLAgent])
def test_rule_bot_copies_do_not_share_their_inner_bot(cls):
    a = cls()
    b = copy.copy(a)
    a.reset(0, RuleConfig(), 1)
    b.reset(1, RuleConfig(), 2)
    inner = lambda x: getattr(x, "h_bot", None) or x.bot  # noqa: E731
    assert inner(a) is not inner(b)
    assert (inner(a).seat, inner(b).seat) == (0, 1)


def test_card_counting_agent_is_reproducible_from_its_seed():
    from icecream_rl.agents.base import DecisionContext  # noqa: F401  (ctx built by act_player)

    def play(seed: int) -> list[int]:
        rules = RuleConfig()
        g = Game(rules)
        g.reset(seed=7)
        bots = [CardCountingAgent() for _ in range(2)]
        for s, bot in enumerate(bots):
            bot.reset(s, rules, seed + s)
        acts = []
        while not g.is_terminal and len(acts) < 400:
            seat = g.current_player
            a = bots[seat].act_player(g.infoset(seat), g.legal_mask())
            acts.append(a)
            g.step(a)
        return acts

    assert play(3) == play(3)


def _game_with_penalty(seed: int = 3) -> Game:
    """A game where some seat has taken a full-hand penalty."""
    from icecream._core.phases import Phase

    rng = np.random.default_rng(seed)
    for s in range(200):
        g = Game(RuleConfig())
        g.reset(seed=seed * 1000 + s)
        while not g.is_terminal:
            st, mask = g.state, g.legal_mask()
            if st.phase == Phase.REACT:
                c = st.current
                wrong = [k for k in range(g.rules.max_slots)
                         if mask[g.layout.encode_match(k)] and st.grids[c, k] != st.last_discard]
                if wrong:
                    g.step(g.layout.encode_match(wrong[0]))
                    if st.penalty_points.any():
                        return g
                    continue
            g.step(int(rng.choice(np.flatnonzero(mask))))
    raise AssertionError("no penalty in 200 games")


def test_flat_batch_encoder_counts_penalties_like_expected_score():
    from icecream_rl.obs.flat import _encode_batch_flat, _encode_single_flat

    g = _game_with_penalty()
    infos = [g.infoset(v) for v in range(g.rules.num_players)]
    batch = _encode_batch_flat(infos)
    for i, info in enumerate(infos):
        np.testing.assert_array_equal(batch[i], _encode_single_flat(info))
    # The penalty shows up in the expected-score features.
    from dataclasses import replace

    bare = [replace(i, penalty_points=None) for i in infos]
    assert not np.array_equal(_encode_batch_flat(bare), batch)


def test_privileged_true_scores_include_penalties():
    from icecream_rl.obs.privileged import encode_privileged_state

    g = _game_with_penalty()
    seat = int(np.flatnonzero(g.state.penalty_points)[0])
    vec = encode_privileged_state(g, seat=seat)
    true_score = float(g.returns()[seat])
    assert vec[-4] == pytest.approx(true_score / 20.0)
