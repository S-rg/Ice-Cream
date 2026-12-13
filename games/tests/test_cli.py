"""Game-specific reference values, and the command line on a game from this package."""

from __future__ import annotations

import os

import pytest

from tabletop_rl.arena import exploitability
from tabletop_rl.core.registry import make
from tabletop_rl.experiments.run import main


def test_cli_trains_a_registered_game(tmp_path, capsys):
    runner = tmp_path / "cfr.py"
    runner.write_text("from tabletop_games.kuhn_poker import KuhnPoker\nfrom tabletop_rl.arena import Arena\n"
                      "from tabletop_rl.learners import CFRPlus\n"
                      "arena = Arena(KuhnPoker, CFRPlus(), name='cfr', max_steps=2000)\n")
    out = str(tmp_path / "cfr")
    main(["train", str(runner), "--out", out, "--progress", "none"])
    main(["exploitability", "--agents", f"ckpt:{os.path.join(out, 'final.pt')}", "random"])
    main(["games"])
    text = capsys.readouterr().out
    assert "nash_conv" in text and "leduc_poker" in text and "piles" in text


def test_exploitability_reference_values():
    # OpenSpiel: uniform Kuhn exploitability 0.4583, uniform Leduc NashConv 4.7472
    assert exploitability(lambda: make("kuhn_poker"), {}).exploitability == pytest.approx(0.458333, abs=1e-5)
    assert exploitability(lambda: make("leduc_poker"), {}).nash_conv == pytest.approx(4.747222, abs=1e-5)
