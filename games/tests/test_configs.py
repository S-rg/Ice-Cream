"""Every shipped config builds, configs resolve by name, and game-specific reference values."""

from __future__ import annotations

import glob
import os

import pytest

import tabletop_games
from tabletop_rl.arena import exploitability
from tabletop_rl.core.registry import make
from tabletop_rl.experiments.pipeline import build_run
from tabletop_rl.experiments.run import main
from tabletop_rl.experiments.store import load_config

ROOT = os.path.dirname(tabletop_games.__file__)
CONFIGS = sorted(glob.glob(os.path.join(ROOT, "*", "configs", "*.yaml")))


def _name(path):
    return f"{os.path.basename(os.path.dirname(os.path.dirname(path)))}/{os.path.basename(path)}"


def test_configs_found():
    assert len(CONFIGS) >= 15


@pytest.mark.parametrize("path", CONFIGS, ids=_name)
def test_config_builds(path):
    cfg = load_config(_name(path))  # by name: "<game>/<file>"
    if "learners" in cfg:
        from tabletop_rl.opponents.population import PopulationLeague

        assert len(PopulationLeague(cfg).learners) == len(cfg["learners"])
        return
    if "search_space" in cfg:
        cfg = load_config(os.path.join(os.path.dirname(path), cfg["base_config"]))
    if cfg["algo"].get("name", "").startswith("spiel"):
        pytest.importorskip("pyspiel")
    setup = build_run(cfg)
    try:
        assert setup.trainer.num_players == setup.make_game().spec.num_players
    finally:
        setup.trainer.close()  # self-play worker processes


def test_unknown_config_name():
    with pytest.raises(FileNotFoundError):
        load_config("connect_four/nope.yaml")


def test_cli_trains_a_shipped_config(tmp_path, capsys):
    out = str(tmp_path / "cfr")
    main(["train", "kuhn_poker/cfr.yaml", "--out", out, "--steps", "2000", "--progress", "none"])
    main(["exploitability", "--agents", f"ckpt:{os.path.join(out, 'final.pt')}", "random"])
    main(["games"])
    text = capsys.readouterr().out
    assert "nash_conv" in text and "leduc_poker" in text and "piles" in text


def test_exploitability_reference_values():
    # OpenSpiel: uniform Kuhn exploitability 0.4583, uniform Leduc NashConv 4.7472
    assert exploitability(lambda: make("kuhn_poker"), {}).exploitability == pytest.approx(0.458333, abs=1e-5)
    assert exploitability(lambda: make("leduc_poker"), {}).nash_conv == pytest.approx(4.747222, abs=1e-5)
