"""Every runner builds (its learner, opponents and game fit together): pytest runners/"""

from __future__ import annotations

import glob
import importlib
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNERS = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(HERE, "*.py"))
                 if not os.path.basename(p).startswith("test_"))
sys.path.insert(0, HERE)


def test_runners_found():
    assert len(RUNNERS) >= 16


@pytest.mark.parametrize("name", RUNNERS)
def test_runner_builds(name):
    mod = importlib.import_module(name)
    if hasattr(mod, "league"):
        cfg = mod.league.to_config()
        assert len(mod.league.build().learners) == len(cfg["learners"])
        mod.league.league.close()
        return
    if not hasattr(mod, "arena"):
        return  # a script built on another runner (the sweep)
    if mod.arena.learner.algo.startswith("spiel"):
        pytest.importorskip("pyspiel")
    setup = mod.arena.build(device="cpu")
    try:
        assert setup.trainer.num_players == setup.make_game().spec.num_players
    finally:
        setup.trainer.close()  # self-play worker processes
