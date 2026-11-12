"""blind_match=False: seats match only cards they know, and are skipped otherwise."""

from __future__ import annotations

import numpy as np

from icecream import Game, RuleConfig
from icecream._core.cards import EMPTY
from icecream._core.phases import Phase
from icecream.replay import SavedGame


def _play(rules: RuleConfig, seeds: range, check) -> int:
    """Random legal play; call check(game) at every REACT decision. Returns how many."""
    rng = np.random.default_rng(0)
    seen = 0
    for seed in seeds:
        game = Game(rules)
        game.reset(seed=seed)
        while not game.is_terminal:
            mask = game.legal_mask()
            if game.state.phase == Phase.REACT:
                check(game, mask)
                seen += 1
            game.step(int(rng.choice(np.flatnonzero(mask))))
    return seen


def test_react_only_offers_known_matching_cards():
    rules = RuleConfig(num_players=4, max_slots=4, blind_match=False)

    def check(game, mask):
        st, curr = game.state, game.state.current
        known = st.known[curr, curr]
        # The seat was only asked because it knows a match.
        assert np.any(known == st.last_discard)
        for slot in range(rules.max_slots):
            legal = mask[game.layout.encode_match(slot)]
            assert legal == (st.grids[curr, slot] != EMPTY and known[slot] == st.last_discard)
            if legal:  # knowledge is never stale: a known match always succeeds
                assert st.grids[curr, slot] == st.last_discard
        assert mask[game.layout.encode_pass()]

    assert _play(rules, range(60), check) > 0


def test_known_only_matching_cuts_react_decisions():
    def count(rules):
        return _play(rules, range(40), lambda g, m: None)

    blind = count(RuleConfig(num_players=4, max_slots=4))
    known = count(RuleConfig(num_players=4, max_slots=4, blind_match=False))
    assert known < blind / 3


def test_rule_hash_and_replay_round_trip():
    default = RuleConfig(num_players=4)
    off = RuleConfig(num_players=4, blind_match=False)
    # The default hash is unchanged by adding the field.
    assert default.rule_hash() == RuleConfig(num_players=4, blind_match=True).rule_hash()
    assert off.rule_hash() != default.rule_hash()

    saved = SavedGame(rules=off, seed=3, player_names=["a", "b", "c", "d"], actions=[])
    data = saved.to_dict()
    assert data["rules"]["blind_match"] is False
    assert SavedGame.from_dict(data).rules == off
    assert "blind_match" not in SavedGame(
        rules=default, seed=3, player_names=["a", "b", "c", "d"], actions=[]
    ).to_dict()["rules"]
