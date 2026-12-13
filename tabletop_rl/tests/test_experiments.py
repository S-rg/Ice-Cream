"""Configs, the training loop (resume, logs, snapshots), checkpoints on disk and the CLI."""

from __future__ import annotations

import glob
import os

import pytest

from tabletop_rl.experiments.pipeline import TrainOptions, build_run, run_experiment, train
from tabletop_rl.experiments.run import main
from tabletop_rl.experiments.store import checkpoint_info, load_agent, load_config

import tabletop_rl.experiments  # noqa: E402

CONFIGS = os.path.join(os.path.dirname(tabletop_rl.experiments.__file__), "configs")  # the installed copy


def _cfg(**over):
    cfg = {"name": "t", "seed": 0, "game": "tictactoe", "max_steps": 2000,
           "model": {"encoder": {"type": "mlp", "hidden": [32]}},
           "algo": {"name": "ppo", "num_envs": 8, "rollout_steps": 16}}
    cfg.update(over)
    return cfg


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(CONFIGS, "*.yaml"))
                                         + glob.glob(os.path.join(CONFIGS, "kaggle", "*.yaml"))))
def test_shipped_configs_build(path):
    cfg = load_config(path)
    if "learners" in cfg:
        from tabletop_rl.opponents.population import PopulationLeague

        league = PopulationLeague(cfg)
        assert len(league.learners) == len(cfg["learners"])
        return
    if "search_space" in cfg:
        base = cfg["base_config"]
        cfg = load_config(os.path.join(CONFIGS, base)) if isinstance(base, str) else base
    if cfg["algo"].get("name", "").startswith("spiel"):
        pytest.importorskip("pyspiel")
    setup = build_run(cfg)
    try:
        assert setup.trainer.num_players == setup.make_game().spec.num_players
    finally:
        setup.trainer.close()  # self-play worker processes


def test_train_resume_reaches_the_same_total(tmp_path):
    out = str(tmp_path / "run")
    setup = build_run(_cfg(max_steps=1000))
    r1 = train(setup, TrainOptions(out_dir=out, progress="none", handle_signals=False))
    assert r1.stop_reason == "budget reached" and os.path.exists(os.path.join(out, "final.pt"))
    setup2 = build_run(_cfg(max_steps=3000))
    r2 = train(setup2, TrainOptions(out_dir=out, resume=True, progress="none", handle_signals=False))
    assert r2.total_steps >= 3000 and r2.updates < r1.updates * 3
    with open(os.path.join(out, "metrics.csv")) as f:
        rows = f.read().strip().splitlines()
    assert rows[0].startswith("step,update,elapsed_s") and len(rows) == 1 + r1.updates + r2.updates


def test_eval_and_league_snapshots(tmp_path):
    out = str(tmp_path / "run")
    cfg = _cfg(max_steps=3000, opponents={"type": "league", "agents": ["random"], "snapshot_every": 1000},
               eval={"every": 1500, "deals": 4, "against": ["random"]})
    res = run_experiment(cfg, out_dir=out, progress="none", handle_signals=False)
    assert "policy_vs_random_win" in res.last_eval
    assert len(glob.glob(os.path.join(out, "league", "snap_step*.pt"))) >= 2
    setup = build_run({**cfg, "max_steps": 4000})
    train(setup, TrainOptions(out_dir=out, resume=True, progress="none", handle_signals=False))
    assert setup.provider.size() >= 2  # snapshots reloaded


def test_fixed_opponents_and_warm_start(tmp_path):
    first = str(tmp_path / "a.pt")
    build_run(_cfg()).trainer.save_checkpoint(first)
    setup = build_run(_cfg(opponents={"type": "fixed", "agents": ["random", "first_legal"]}, init_from=first))
    train(setup, TrainOptions(progress="none", handle_signals=False))
    assert setup.trainer.total_steps >= 2000


def test_store_selects_policies(tmp_path):
    path = str(tmp_path / "seats.pt")
    cfg = _cfg(game={"id": "kuhn_poker", "num_players": 3},
               algo={"name": "ppo", "shared_policy": False, "num_envs": 4, "rollout_steps": 8})
    build_run(cfg).trainer.save_checkpoint(path)
    info = checkpoint_info(path)
    assert info.policy_names == ["seat0", "seat1", "seat2"]
    assert info.manifest["game_config"] == {"id": "kuhn_poker", "num_players": 3}
    from tabletop_rl.agents.base import SeatAgent
    from tabletop_rl.arena import evaluate
    from tabletop_rl.core.registry import game_factory

    whole = load_agent(path)  # one policy per seat: plays the one for the seat it sits in
    assert isinstance(whole, SeatAgent) and len(whole.agents) == 3
    evaluate(game_factory({"id": "kuhn_poker", "num_players": 3}), [whole, "random", "random"], deals=3)
    assert load_agent(path + "#seat2").name.endswith("#seat2")


def test_cli_end_to_end(tmp_path, capsys):
    out = str(tmp_path / "cfr")
    main(["train", os.path.join(CONFIGS, "cfr_kuhn.yaml"), "--out", out, "--steps", "5000", "--progress", "none"])
    ckpt = os.path.join(out, "final.pt")
    main(["inspect", ckpt])
    main(["exploitability", "--agents", f"ckpt:{ckpt}", "random"])
    main(["eval", "--agents", f"ckpt:{ckpt}", "random", "--deals", "10"])  # game taken from the checkpoint
    main(["tournament", "--game", "{id: kuhn_poker, num_players: 3}", "--agents", "random", "first_legal",
          "mcts:simulations=4", "--deals", "2"])
    main(["algos"])
    text = capsys.readouterr().out
    assert "cfr_plus" in text and "nash_conv" in text and "ordinal" in text


def test_bundled_config_by_name():
    assert load_config("kaggle/ppo_connect4.yaml")["name"] == "ppo_connect4_kaggle"


def test_alphazero_self_play_workers():
    from tabletop_rl.algos import build_trainer
    from tabletop_rl.core.registry import game_factory

    tr = build_trainer({"name": "alphazero", "num_envs": 4, "rollout_steps": 4, "simulations": 4, "min_replay": 16,
                        "batch_size": 16, "num_workers": 2}, game_factory("tictactoe"), seed=0, device="cpu",
                       model={"encoder": {"type": "mlp", "hidden": [16]}})
    try:
        for _ in range(4):
            m = tr.train_step()
        assert tr.total_steps >= 4 * 16 and len(tr.replay) > 0 and "policy_loss" in m
    finally:
        tr.close()
    assert tr.workers is None
