"""Tests for the shared training pipeline, checkpoint loading and multiplayer CLI paths."""

from __future__ import annotations

import json
import os

import pytest
import torch

from icecream import ActionLayout, RuleConfig
from icecream_rl.agents.registry import build_agent
from icecream_rl.arena.benchmarks import get_benchmark_rules, get_benchmark_suite
from icecream_rl.arena.multiplayer import (
    format_multiplayer_standings,
    multiplayer_round_robin,
)
from icecream_rl.experiments.pipeline import (
    TrainOptions,
    build_run,
    evaluate,
    pick_past_snapshots,
    resolve_model_cfg,
    train,
)
from icecream_rl.experiments.store import (
    checkpoint_info,
    load_agent_checkpoint,
    parse_ckpt_spec,
)

RULES_4P = RuleConfig(num_players=4, max_slots=4)


def cfg_4p(**over):
    cfg = {
        "name": "t4p",
        "seed": 0,
        "rules": {"num_players": 4, "max_slots": 4},
        "model": {"name": "gru_flat", "hidden_dim": 16},
        "algo": {
            "name": "mappo",
            "shared_policy": False,
            "num_envs": 2,
            "rollout_steps": 8,
            "epochs": 1,
        },
        "budget": {"total_steps": 32},
    }
    cfg.update(over)
    return cfg


def cfg_2p_ppo():
    return {
        "name": "t2p",
        "rules": {"num_players": 2, "max_slots": 4},
        "model": {"name": "gru_flat", "hidden_dim": 16},
        "algo": {"name": "ppo", "num_envs": 2, "rollout_steps": 8, "epochs": 1},
        "budget": {"total_steps": 32},
    }


QUIET = dict(progress="none", handle_signals=False, eval_every=0)


# --------------------------------------------------------------------- setup


def test_resolve_model_cfg_forces_flat_action_space():
    cfg = resolve_model_cfg({"name": "gru_flat", "num_players": 2}, RULES_4P)
    assert cfg["num_players"] == 4 and cfg["max_slots"] == 4


def test_resolve_model_cfg_leaves_token_models_alone():
    raw = {"name": "deepsets_gru", "max_slots": 6}
    assert resolve_model_cfg(raw, RULES_4P) == raw


def test_per_seat_models_are_independently_initialized():
    setup = build_run(cfg_4p())
    models = setup.trainer.models
    assert len(models) == 4
    w0 = next(models[0].parameters())
    assert not torch.equal(w0, next(models[1].parameters()))
    want = ActionLayout(4, 4).total_actions
    assert all(m.layout.total_actions == want for m in models)


def test_seat_models_override_architecture():
    setup = build_run(
        cfg_4p(seat_models=[{"hidden_dim": 16}, {"name": "flat_mlp", "hidden_dim": 8}])
    )
    names = [type(m).__name__ for m in setup.trainer.models]
    assert names == ["GRUFlatPolicyNet", "FlatMLPPolicyNet"] * 2


def test_seed_makes_initialization_reproducible():
    a = next(build_run(cfg_4p()).trainer.models[0].parameters())
    b = next(build_run(cfg_4p()).trainer.models[0].parameters())
    assert torch.equal(a, b)


def test_ppo_builds_and_trains_through_pipeline():
    # PPO used to crash at construction because it was handed model_cfg.
    setup = build_run(cfg_2p_ppo())
    res = train(setup, TrainOptions(**QUIET))
    assert res.stop_reason == "budget reached"
    assert res.total_steps >= 32


def test_stub_trainers_only_get_kwargs_they_accept():
    cfg = cfg_2p_ppo()
    cfg["algo"] = {"name": "a2c"}
    setup = build_run(cfg, max_steps=150)
    assert train(setup, TrainOptions(**QUIET)).total_steps >= 150


# ------------------------------------------------------------- training loop


def test_run_directory_outputs_and_resume(tmp_path):
    out = str(tmp_path / "run")
    setup = build_run(cfg_4p(), max_steps=16)
    first = train(setup, TrainOptions(out_dir=out, **QUIET))
    for f in ("ckpt_latest.pt", "final.pt", "metrics.csv", "eval.csv",
              "action_mix.csv", "config_used.yaml", "state.json"):
        assert os.path.exists(os.path.join(out, f)), f
    with open(os.path.join(out, "state.json")) as f:
        assert json.load(f)["stop_reason"] == "budget reached"

    resumed = build_run(cfg_4p(), max_steps=48)
    res = train(resumed, TrainOptions(out_dir=out, resume=True, **QUIET))
    assert res.total_steps > first.total_steps
    assert res.total_steps >= 48


def test_resume_without_run_directory_is_rejected():
    with pytest.raises(ValueError):
        train(build_run(cfg_4p()), TrainOptions(resume=True, **QUIET))


def test_evaluate_restores_train_mode():
    setup = build_run(cfg_4p())
    for m in setup.trainer.models:
        m.train()
    row = evaluate(setup.trainer, setup.rules, eval_deals=1, anchor_games=4, eval_seed=1)
    assert "seat0_winrate" in row and "seat3_vs_heuristic_winrate" in row
    assert all(m.training for m in setup.trainer.models)


# --------------------------------------------------------------- checkpoints


def test_parse_ckpt_spec():
    assert parse_ckpt_spec("a/b.pt") == ("a/b.pt", None)
    assert parse_ckpt_spec("a/b.pt#seat3") == ("a/b.pt", 3)
    assert parse_ckpt_spec("a/b.pt#2") == ("a/b.pt", 2)
    with pytest.raises(ValueError):
        parse_ckpt_spec("a/b.pt#seatx")


def test_load_each_seat_of_heterogeneous_checkpoint(tmp_path):
    setup = build_run(
        cfg_4p(seat_models=[{"hidden_dim": 16}, {"name": "flat_mlp", "hidden_dim": 8}])
    )
    path = str(tmp_path / "c.pt")
    setup.trainer.save_checkpoint(path)

    info = checkpoint_info(path)
    assert info.num_policies == 4
    assert info.model_cfgs[1]["name"] == "flat_mlp"

    for seat in range(4):
        agent = build_agent(f"ckpt:{path}#seat{seat}")
        want = setup.trainer.models[seat].state_dict()
        got = agent.model.state_dict()
        assert all(torch.equal(want[k], got[k]) for k in want)
        assert agent.model.layout.num_players == 4

    with pytest.raises(ValueError):
        load_agent_checkpoint(path, seat=4)


def test_ppo_checkpoint_round_trips_to_agent(tmp_path):
    setup = build_run(cfg_2p_ppo())
    path = str(tmp_path / "p.pt")
    setup.trainer.save_checkpoint(path)
    agent = build_agent(f"ckpt:{path}")
    assert agent.model.hidden_dim == 16


def test_ppo_refuses_to_resume_under_other_rules(tmp_path):
    setup = build_run(cfg_2p_ppo())
    path = str(tmp_path / "p.pt")
    setup.trainer.save_checkpoint(path)
    cfg = cfg_2p_ppo()
    cfg["rules"]["powers_enabled"] = False
    with pytest.raises(ValueError):
        build_run(cfg).trainer.load_checkpoint(path)


# --------------------------------------------------------- multiplayer arena


def test_benchmark_rules_cover_multiplayer_suites():
    assert get_benchmark_rules("core4p").num_players == 4
    assert get_benchmark_rules("nplayer").num_players == 3
    with pytest.raises(ValueError):
        get_benchmark_suite("nplayer")  # the 2-player Arena cannot play it
    assert get_benchmark_suite("core2p").rules.num_players == 2


def test_multiplayer_round_robin_plays_every_table():
    pool = {
        "h": build_agent("heuristic"),
        "r1": build_agent("random"),
        "r2": build_agent("random"),
        "r3": build_agent("random"),
        "r4": build_agent("random"),
    }
    res = multiplayer_round_robin(pool, RULES_4P, n_deals=1, seed=3)
    assert len(res.tables) == 5  # C(5, 4)
    rows = {r["name"]: r for r in res.standings()}
    assert all(r["tables"] == 4 and r["games"] == 16 for r in rows.values())
    assert "| rank |" in format_multiplayer_standings(res)


# ------------------------------------------------------- past-snapshot matches


def test_pick_past_snapshots():
    snaps = [(100, "a"), (200, "b"), (300, "c"), (400, "d")]
    assert pick_past_snapshots(snaps, 100) == {}
    assert pick_past_snapshots(snaps, 150) == {"prev": (100, "a"), "half": (100, "a")}
    # Never the current step's own snapshot, and half is nearest step / 2.
    assert pick_past_snapshots(snaps, 400) == {"prev": (300, "c"), "half": (200, "b")}


def _eval_rows(out):
    import csv

    with open(os.path.join(out, "eval.csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_eval_plays_past_snapshots_per_seat(tmp_path):
    out = str(tmp_path / "run")
    opts = dict(QUIET, eval_every=16, snapshot_every=16, anchor_games=4, eval_deals=1)
    train(build_run(cfg_4p(), max_steps=48), TrainOptions(out_dir=out, **opts))
    rows = _eval_rows(out)
    assert len(rows) >= 2
    # The first evaluation has no older snapshot to play.
    assert rows[0]["prev_step"] == "" and rows[0]["seat0_vs_prev_winrate"] == ""
    last = rows[-1]
    assert int(last["prev_step"]) < int(last["step"])
    assert int(last["half_step"]) <= int(last["prev_step"])
    for seat in range(4):
        for ref in ("prev", "half"):
            assert 0.0 <= float(last[f"seat{seat}_vs_{ref}_winrate"]) <= 1.0
    assert not [k for k in last if k and k.endswith("_error")]


def test_eval_plays_past_snapshots_two_player(tmp_path):
    out = str(tmp_path / "run")
    opts = dict(QUIET, eval_every=16, snapshot_every=16, anchor_games=2, eval_deals=1)
    train(build_run(cfg_2p_ppo(), max_steps=48), TrainOptions(out_dir=out, **opts))
    last = _eval_rows(out)[-1]
    assert 0.0 <= float(last["policy_vs_prev_winrate"]) <= 1.0


def test_past_eval_can_be_disabled(tmp_path):
    out = str(tmp_path / "run")
    opts = dict(QUIET, eval_every=16, snapshot_every=16, anchor_games=4, eval_deals=1)
    train(build_run(cfg_4p(), max_steps=48), TrainOptions(out_dir=out, past_eval=False, **opts))
    assert all(r["prev_step"] == "" for r in _eval_rows(out))


@pytest.mark.parametrize("make_cfg", [cfg_4p, cfg_2p_ppo])
def test_cosine_schedule_checkpoint_reloads(tmp_path, make_cfg):
    # The cosine schedule used to leave a NumPy scalar in the optimizer state,
    # which torch.load refuses, so such a run could be neither resumed nor played.
    cfg = make_cfg()
    cfg["algo"]["lr_schedule"] = "cosine"
    out = str(tmp_path / "run")
    train(build_run(cfg, max_steps=32), TrainOptions(out_dir=out, **QUIET))
    latest = os.path.join(out, "ckpt_latest.pt")
    assert build_agent(f"ckpt:{latest}") is not None
    res = train(build_run(cfg, max_steps=64), TrainOptions(out_dir=out, resume=True, **QUIET))
    assert res.total_steps >= 64
