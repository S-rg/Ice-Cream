"""Ties for the lowest score are recorded, not silently credited to seat 0."""

from __future__ import annotations

import numpy as np

from icecream import HeuristicPlayer, RuleConfig
from icecream.referee import play_game, winning_seats


def test_winning_seats_lists_every_tied_seat():
    assert winning_seats(np.array([3.0, 3.0, 7.0])) == [0, 1]
    assert winning_seats([9.0, 2.0]) == [1]


def test_play_game_reports_winners_and_tie_metadata():
    rules = RuleConfig()
    saw_tie = False
    for seed in range(60):
        players = [HeuristicPlayer(), HeuristicPlayer()]
        for s, p in enumerate(players):
            p.reset(s, rules, seed * 10 + s)
        res = play_game(players, rules=rules, seed=seed)
        assert res.winners == winning_seats(res.scores)
        assert res.winner == res.winners[0]
        meta = res.to_saved_game().metadata
        assert meta["winners"] == res.winners
        saw_tie |= len(res.winners) > 1
    assert saw_tie, "expected at least one tied game in 60 seeds"
