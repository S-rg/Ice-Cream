"""``tabletop-rl kaggle`` against a fake ``kaggle`` CLI that runs the job script locally (no Kaggle account)."""
import json
import os
import stat
import sys

import pytest

from tabletop_rl.experiments import kaggle
from tabletop_rl.experiments.run import main as cli

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = """
name: tiny_ttt
seed: 0
game: toy_games:TicTacToe
max_steps: 30000
model: {encoder: {type: mlp, hidden: [16]}}
algo: {name: ppo, num_envs: 8, rollout_steps: 16, epochs: 1}
eval: {every: 1_000_000}
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    sim = tmp_path / "kaggle"
    sim.mkdir()
    bin_ = tmp_path / "kaggle-bin"
    bin_.write_text(f"#!/bin/sh\nexec {sys.executable} {os.path.join(HERE, 'fake_kaggle.py')} \"$@\"\n")
    bin_.chmod(bin_.stat().st_mode | stat.S_IEXEC)
    accts = tmp_path / "accounts"
    for user in ("alice", "bob"):
        (accts / user).mkdir(parents=True)
        (accts / user / "access_token").write_text(f"KGAT_{user}")
    monkeypatch.setattr(kaggle, "ACCOUNTS_DIR", accts)
    monkeypatch.setattr(kaggle, "KAGGLE_BIN", str(bin_))
    monkeypatch.setenv("FAKE_KAGGLE_DIR", str(sim))
    monkeypatch.setenv("FAKE_KAGGLE_CHARGE", "1")
    monkeypatch.chdir(tmp_path)

    def set_quota(**left):
        (sim / "quota.json").write_text(json.dumps(
            {u: {"used": 30 - h, "total": 30, "refresh": "2026-12-19T00:00:00+00:00"} for u, h in left.items()}))
    (tmp_path / "tiny.yaml").write_text(CONFIG)
    return set_quota, sim


def test_quota_and_account_choice(fake, capsys):
    set_quota, _ = fake
    set_quota(alice=12, bob=3.5)
    cli(["kaggle", "accounts"])
    out = capsys.readouterr().out
    assert "alice" in out and "12.0h" in out and "3.5h" in out
    assert kaggle.pick_account(11.5)[0].user == "alice"
    assert kaggle.pick_account(11.5, busy=frozenset({"alice"}))[0].user == "bob"
    set_quota(alice=0.3, bob=0.1)
    with pytest.raises(kaggle.NoQuota):
        kaggle.pick_account(11.5)


def test_run_moves_between_accounts_until_done(fake):
    set_quota, sim = fake
    set_quota(alice=12, bob=13)
    cli(["kaggle", "submit", "tiny.yaml", "--hours", "0.0003"])   # ~1 s of training a session
    st = kaggle.load_state("runs/kaggle", "tiny-ttt")
    assert st["sessions"][0]["account"] == "bob"                    # most time left
    steps = []
    for _ in range(40):
        st = kaggle.load_state("runs/kaggle", "tiny-ttt")
        kind = kaggle.continue_run(st, "runs/kaggle", None, 0.0003, kaggle.ACCELERATOR)
        steps.append(kaggle.result(st, "runs/kaggle").get("state", {}).get("total_steps"))
        if kind != kaggle.RUNNING:
            break
    assert kind == kaggle.DONE, open(next(sim.rglob("log.txt"))).read()[-2000:]
    st = kaggle.load_state("runs/kaggle", "tiny-ttt")
    users = [s["account"] for s in st["sessions"]]
    assert len(users) >= 2 and {"alice", "bob"} <= set(users), users   # moved over, private datasets and all
    assert steps == sorted(steps) and steps[-1] >= 30000                  # each session continued the last
    assert all(s["resume"] for s in st["sessions"][1:])
    # The code went up once per account, not once per session.
    for user in ("alice", "bob"):
        wheels = {p.name.split("-")[0] for p in (sim / "datasets" / user / "tabletop-rl-wheel").glob("*.whl")}
        assert "tabletop_rl" in wheels  # plus a wheel per installed game package, if any


def test_submit_refuses_to_clobber_a_run(fake):
    set_quota, _ = fake
    set_quota(alice=12, bob=0)
    cli(["kaggle", "submit", "tiny.yaml", "--hours", "0.0005"])
    with pytest.raises(SystemExit, match="already exists"):
        cli(["kaggle", "submit", "tiny.yaml"])
