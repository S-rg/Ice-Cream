"""Run training on Kaggle GPUs from the command line, over one or more Kaggle accounts.

    tabletop-rl kaggle accounts                       each account's weekly GPU hours left
    tabletop-rl kaggle bench                          run `tabletop-rl bench` on a Kaggle GPU
    tabletop-rl kaggle submit CONFIG [--name RUN]     start a training run on the account with most GPU time left
    tabletop-rl kaggle status [RUN]                   where each run is
    tabletop-rl kaggle fetch RUN                      download its outputs to runs/kaggle/RUN/output
    tabletop-rl kaggle continue RUN                   fetch, then continue it (on whichever account has time)
    tabletop-rl kaggle watch RUN                      keep continuing it until it reaches max_steps

Accounts are folders under ``~/.config/tabletop-rl/kaggle-accounts/`` (or ``$TABLETOP_RL_KAGGLE_ACCOUNTS``),
each named after the Kaggle username and holding that account's ``access_token`` (Kaggle -> Settings -> API ->
Create New Token) or legacy ``kaggle.json``. ``tabletop-rl kaggle add-account USER`` creates one. Every
``kaggle`` CLI call runs with one account's credentials, so the accounts never mix.

Each session uploads wheels of tabletop-rl and the installed game packages (``games/``) as a private
dataset ``USER/tabletop-rl-wheel`` (only when the code changed) and
pushes a private script kernel ``USER/tabletop-rl-RUN`` with a GPU and no Internet. Continuing a run uploads the
previous session's run directory as the private dataset ``USER/tabletop-rl-run-RUN``, so a run can move between
accounts. Local state lives in ``runs/kaggle/RUN/``.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import getpass
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

ACCOUNTS_DIR = Path(os.environ.get("TABLETOP_RL_KAGGLE_ACCOUNTS",
                                   Path.home() / ".config" / "tabletop-rl" / "kaggle-accounts"))
KAGGLE_BIN = os.environ.get("TABLETOP_RL_KAGGLE_BIN", "kaggle")
PKG_DIR = Path(__file__).resolve().parents[1]          # .../src/tabletop_rl
SESSION_LIMIT_H = 12.0                                  # Kaggle stops a GPU session after 12 hours
DEFAULT_HOURS = 11.5                                    # leave time to install, save and upload outputs
QUOTA_MARGIN_H = 0.25
MIN_HOURS = 0.5                                         # not worth starting a session for less
ACCELERATOR = "NvidiaTeslaT4"                           # GPU T4 x2
DONE, RUNNING, FAILED = "done", "running", "failed"


class KaggleError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- accounts

@dataclass
class Account:
    user: str
    path: Path

    def env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items()
               if k not in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR")}
        env["KAGGLE_CONFIG_DIR"] = str(self.path)
        token = self.path / "access_token"
        if token.exists():
            env["KAGGLE_API_TOKEN"] = str(token)        # the CLI reads the token from this file
        elif (Path.home() / ".kaggle" / "access_token").exists():
            raise KaggleError(f"account {self.user} has only kaggle.json, but ~/.kaggle/access_token exists and the "
                              f"kaggle CLI would use that instead. Give {self.path} an access_token file.")
        return env

    def kaggle(self, *args: str, check: bool = True) -> str:
        try:
            proc = subprocess.run([KAGGLE_BIN, *args], env=self.env(), capture_output=True, text=True)
        except FileNotFoundError:
            raise KaggleError(f"`{KAGGLE_BIN}` not found: pip install kaggle") from None
        out = proc.stdout + proc.stderr
        if check and proc.returncode != 0:
            raise KaggleError(f"[{self.user}] kaggle {' '.join(args)} failed:\n{out.strip()}")
        return out

    def quota(self) -> "Quota":
        rows = list(csv.DictReader(io.StringIO(_csv_part(self.kaggle("quota", "--csv")))))
        gpu = next((r for r in rows if r.get("resource", "").upper() == "GPU"), None)
        if gpu is None:
            raise KaggleError(f"[{self.user}] no GPU quota reported (is the account phone-verified?)")
        refresh = gpu.get("refreshAt") or ""
        return Quota(self.user, _hours(gpu["used"]), _hours(gpu["remaining"]), _hours(gpu["total"]),
                     dt.datetime.fromisoformat(refresh) if refresh else None)


@dataclass
class Quota:
    user: str
    used: float
    remaining: float
    total: float
    refresh: Optional[dt.datetime]


def _hours(s: str) -> float:
    return float(s.strip().rstrip("h") or 0)


def _csv_part(out: str) -> str:
    """The CSV the CLI printed, without any warning lines in front of it."""
    lines = out.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("resource")), None)
    if start is None:
        raise KaggleError(f"unexpected `kaggle quota` output:\n{out.strip()}")
    return "\n".join(lines[start:])


def accounts() -> list[Account]:
    if not ACCOUNTS_DIR.is_dir():
        return []
    return [Account(p.name, p) for p in sorted(ACCOUNTS_DIR.iterdir())
            if p.is_dir() and ((p / "access_token").exists() or (p / "kaggle.json").exists())]


def account(user: str) -> Account:
    for a in accounts():
        if a.user == user:
            return a
    raise KaggleError(f"no account {user!r} in {ACCOUNTS_DIR} (tabletop-rl kaggle add-account {user})")


def quotas(accs: list[Account]) -> list[tuple[Account, Optional[Quota], Optional[str]]]:
    rows = []
    for a in accs:
        try:
            rows.append((a, a.quota(), None))
        except KaggleError as exc:
            rows.append((a, None, str(exc).splitlines()[-1]))
    return rows


def pick_account(want_hours: float, user: Optional[str] = None, busy: frozenset = frozenset()
                 ) -> tuple[Account, Quota]:
    """The account with the most GPU time left, or ``user``; skips accounts running one of our kernels."""
    if user:
        a = account(user)
        return a, a.quota()
    rows = [(a, q) for a, q, _ in quotas(accounts()) if q is not None and a.user not in busy]
    if not rows:
        raise KaggleError(f"no usable account in {ACCOUNTS_DIR}" + (f" (busy: {', '.join(sorted(busy))})" if busy else ""))
    a, q = max(rows, key=lambda r: r[1].remaining)
    if q.remaining - QUOTA_MARGIN_H < min(want_hours, MIN_HOURS):
        raise NoQuota(rows)
    return a, q


class NoQuota(KaggleError):
    def __init__(self, rows):
        self.refresh = min((q.refresh for _, q in rows if q.refresh), default=None)
        left = ", ".join(f"{a.user} {q.remaining:.1f}h" for a, q in rows)
        super().__init__(f"no account has GPU time left ({left}); quotas refresh at {self.refresh}")


# ----------------------------------------------------------------------------- local run state

def run_dir(root: str, name: str) -> Path:
    return Path(root) / name


def load_state(root: str, name: str) -> dict[str, Any]:
    p = run_dir(root, name) / "job.json"
    if not p.exists():
        raise KaggleError(f"no Kaggle run {name!r} in {root}")
    return json.loads(p.read_text())


def save_state(root: str, state: dict[str, Any]) -> None:
    d = run_dir(root, state["run"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.json").write_text(json.dumps(state, indent=2))


def all_states(root: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(Path(root).glob("*/job.json"))]


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30].strip("-")
    if len(s) < 3:
        raise KaggleError(f"run name {name!r} is too short once cleaned up ({s!r})")
    return s


# ----------------------------------------------------------------------------- uploads

def code_projects() -> list[Path]:
    """Source folders to ship: tabletop-rl, and every installed package providing games by entry point
    (``games/`` in this repository), each found as the nearest folder above its code with a pyproject.toml."""
    import importlib.util

    from ..core.registry import _entry_points

    projects = [PKG_DIR.parents[1]]
    for ep in _entry_points().values():
        spec = importlib.util.find_spec(ep.value.split(":")[0].split(".")[0])
        locs = list(spec.submodule_search_locations or []) if spec else []
        for d in [Path(l).resolve() for l in locs][:1]:
            for up in (d, *d.parents):
                if (up / "pyproject.toml").exists():
                    if up not in projects:
                        projects.append(up)
                    break
    for p in projects:
        if not (p / "pyproject.toml").exists():
            raise KaggleError(f"{p} is not a source checkout; the Kaggle runner builds wheels from source "
                              "(pip install -e tabletop_rl -e games)")
    return projects


_SKIP_NAMES = ("build", "dist", "__pycache__", ".pytest_cache", "runs", "tests")
_SKIP = shutil.ignore_patterns(*_SKIP_NAMES, "*.egg-info")


def _shipped(rel: Path) -> bool:
    return not any(part in _SKIP_NAMES or part.endswith(".egg-info") for part in rel.parts)


def source_hash() -> str:
    h = hashlib.sha256()
    for project in code_projects():
        for p in sorted(project.rglob("*")):
            rel = p.relative_to(project)
            if p.is_file() and _shipped(rel) and p.suffix != ".pyc":
                h.update(f"{project.name}/{rel}".encode())
                h.update(p.read_bytes())
    return h.hexdigest()[:16]


def build_wheels(dest: Path) -> list[Path]:
    wheels = []
    for project in code_projects():
        with tempfile.TemporaryDirectory() as tmp:
            # Build from a copy so no build/ or egg-info lands in the checkout.
            src = Path(tmp) / project.name
            shutil.copytree(project, src, ignore=_SKIP)
            before = set(dest.glob("*.whl"))
            proc = subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "--no-build-isolation",
                                   "-w", str(dest), str(src)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise KaggleError(f"building the wheel of {project} failed:\n" + proc.stdout + proc.stderr)
        wheels += sorted(set(dest.glob("*.whl")) - before)
    return wheels


def wait_dataset(acc: Account, ds: str, timeout: float = 900) -> None:
    end = time.time() + timeout
    while time.time() < end:
        out = acc.kaggle("datasets", "status", ds, check=False).strip().lower()
        if "ready" in out:
            return
        if "error" in out or "fail" in out:
            raise KaggleError(f"dataset {ds} failed to process: {out}")
        time.sleep(10)
    raise KaggleError(f"dataset {ds} still not ready after {timeout:.0f}s")


def upload_dataset(acc: Account, ds_slug: str, title: str, files: list[Path], note: str) -> str:
    """Create or version the private dataset ``acc.user/ds_slug`` holding ``files``; returns its id."""
    ds = f"{acc.user}/{ds_slug}"
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            shutil.copy(f, tmp)
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(
            {"title": title, "id": ds, "licenses": [{"name": "other"}]}))
        status = acc.kaggle("datasets", "status", ds, check=False).lower()
        if any(w in status for w in ("ready", "pending", "processing")):
            acc.kaggle("datasets", "version", "-p", tmp, "-m", note, "-q", "-d")
        else:
            acc.kaggle("datasets", "create", "-p", tmp, "-q")
    print(f"  uploaded {', '.join(f.name for f in files)} to dataset {ds}; waiting for Kaggle to process it")
    wait_dataset(acc, ds)
    return ds


def ensure_wheel(acc: Account) -> str:
    """Upload wheels of tabletop-rl and the game packages to ``acc.user/tabletop-rl-wheel``, unless that
    account already has this version of the code."""
    marker = acc.path / "uploaded_code.json"
    h = source_hash()
    ds = f"{acc.user}/tabletop-rl-wheel"
    if marker.exists() and json.loads(marker.read_text()).get("hash") == h:
        print(f"  {ds} already holds this code")
        return ds
    with tempfile.TemporaryDirectory() as tmp:
        upload_dataset(acc, "tabletop-rl-wheel", "tabletop-rl-wheel", build_wheels(Path(tmp)), f"code {h}")
    marker.write_text(json.dumps({"hash": h, "at": _now()}))
    return ds


def upload_run(acc: Account, state: dict[str, Any], root: str) -> str:
    """Upload the last fetched run directory as ``acc.user/tabletop-rl-run-RUN`` (one run.tar)."""
    src = run_dir(root, state["run"]) / "output" / state["run"]
    if not (src / "ckpt_latest.pt").exists():
        raise KaggleError(f"no checkpoint in {src}: fetch the run first, or it never saved one")
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "run.tar"
        with tarfile.open(tar, "w") as t:
            t.add(src, arcname=state["run"])
        return upload_dataset(acc, f"tabletop-rl-run-{state['run']}"[:50], f"tabletop-rl run {state['run']}"[:50],
                              [tar], f"after session {len(state['sessions'])}")


# ----------------------------------------------------------------------------- kernels

def push_kernel(acc: Account, kernel_slug: str, params: dict[str, Any], datasets: list[str],
                accelerator: str) -> str:
    kid = f"{acc.user}/{kernel_slug}"
    with tempfile.TemporaryDirectory() as tmp:
        job = (PKG_DIR / "experiments" / "kaggle_job.py").read_text()
        (Path(tmp) / "job.py").write_text(f"PARAMS = {params!r}\n" + job)
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps({
            "id": kid, "title": kernel_slug, "code_file": "job.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": datasets, "competition_sources": [], "kernel_sources": [], "model_sources": []}))
        out = acc.kaggle("kernels", "push", "-p", tmp, "--accelerator", accelerator)
    print("  " + out.strip().replace("\n", "\n  "))
    return kid


def kernel_status(acc: Account, kid: str) -> tuple[str, str]:
    """(done | running | failed, raw status text)."""
    out = acc.kaggle("kernels", "status", kid, check=False)
    m = re.search(r'has status "([^"]+)"', out)
    raw = (m.group(1) if m else out.strip()).split(".")[-1].lower()
    if raw in ("complete", "completed"):
        return DONE, raw
    if raw in ("running", "queued", "new", "pending"):
        return RUNNING, raw
    return FAILED, (raw + ("  " + out.strip() if "failure" in out.lower() else ""))


def fetch(state: dict[str, Any], root: str) -> Path:
    s = state["sessions"][-1]
    acc = account(s["account"])
    dest = run_dir(root, state["run"]) / "output"
    tmp = dest.with_name("output.new")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    acc.kaggle("kernels", "output", s["kernel"], "-p", str(tmp), "-o", "-q")
    # Kaggle keeps only the last session's /kaggle/working: replace the local copy as a whole.
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    s["fetched"] = _now()
    save_state(root, state)
    return dest


def result(state: dict[str, Any], root: str) -> dict[str, Any]:
    p = run_dir(root, state["run"]) / "output" / "job_result.json"
    return json.loads(p.read_text()) if p.exists() else {}


def finished_training(res: dict[str, Any]) -> bool:
    st = res.get("state", {})
    return st.get("stop_reason") == "budget reached" or (
        bool(st.get("max_steps")) and st.get("total_steps", 0) >= st["max_steps"])


def busy_accounts(root: str) -> frozenset:
    busy = set()
    for st in all_states(root):
        s = st["sessions"][-1] if st.get("sessions") else None
        if s and not s.get("fetched"):
            try:
                if kernel_status(account(s["account"]), s["kernel"])[0] == RUNNING:
                    busy.add(s["account"])
            except KaggleError:
                pass
    return frozenset(busy)


def start_session(state: dict[str, Any], root: str, user: Optional[str], hours: Optional[float],
                  accelerator: str, resume: bool) -> dict[str, Any]:
    want = hours or DEFAULT_HOURS
    acc, q = pick_account(want, user, busy_accounts(root) if not user else frozenset())
    hours = min(want, SESSION_LIMIT_H - 0.5, q.remaining - QUOTA_MARGIN_H)
    if hours <= 0:
        raise KaggleError(f"{acc.user} has {q.remaining:.2f}h of GPU time left")
    print(f"account {acc.user}: {q.remaining:.1f}h of {q.total:.0f}h GPU left this week; session of {hours:.2f}h")
    datasets = [ensure_wheel(acc)]
    if resume:
        datasets.append(upload_run(acc, state, root))
    params = {"mode": state["mode"], "run": state["run"], "hours": hours, "resume": resume,
              "config_text": state.get("config_text", ""), "train_args": state.get("train_args", []),
              "bench_args": state.get("bench_args", [])}
    kid = push_kernel(acc, state["kernel_slug"], params, datasets, accelerator)
    state["sessions"].append({"account": acc.user, "kernel": kid, "hours": hours, "started": _now(),
                              "resume": resume})
    save_state(root, state)
    print(f"started {kid}: https://www.kaggle.com/code/{kid}")
    return state


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- commands

def cmd_add_account(a) -> None:
    d = ACCOUNTS_DIR / a.user
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(ACCOUNTS_DIR, 0o700)
    os.chmod(d, 0o700)
    if a.from_file:
        token = Path(a.from_file).read_text().strip()
    else:
        token = getpass.getpass(f"API token for {a.user} (Kaggle -> Settings -> API -> Create New Token): ").strip()
    if token.startswith("{"):
        target = d / "kaggle.json"
    else:
        target = d / "access_token"
    target.write_text(token)
    os.chmod(target, 0o600)
    print(f"saved {target}")
    q = Account(a.user, d).quota()
    print(f"{a.user}: {q.remaining:.1f}h of {q.total:.0f}h GPU left, refreshes {q.refresh}")


def cmd_accounts(a) -> None:
    accs = accounts()
    if not accs:
        print(f"no accounts yet: tabletop-rl kaggle add-account USERNAME  (stored in {ACCOUNTS_DIR})")
        return
    print(f"{'account':<20}{'GPU left':>10}{'used':>9}{'total':>8}   refreshes")
    for acc, q, err in quotas(accs):
        if q is None:
            print(f"{acc.user:<20}  {err}")
        else:
            print(f"{acc.user:<20}{q.remaining:>9.1f}h{q.used:>8.1f}h{q.total:>7.0f}h   {q.refresh or '?'}")


def cmd_submit(a) -> None:
    from .store import load_config, resolve_config
    import yaml

    if a.cmd == "bench":
        name, mode, config_text, train_args = "bench", "bench", "", []
    else:
        cfg_path = resolve_config(a.config)
        config_text = Path(cfg_path).read_text()
        name = a.name or load_config(cfg_path).get("name") or Path(cfg_path).stem
        mode, train_args = "train", (["--steps", str(a.steps)] if a.steps else [])
        yaml.safe_load(config_text)
    name = slug(name)
    if a.cmd != "bench" and (run_dir(a.root, name) / "job.json").exists() and not a.force:
        raise KaggleError(f"run {name!r} already exists in {a.root}: `continue` it, pick another --name, "
                          "or --force to start it again from scratch")
    state = {"run": name, "mode": mode, "kernel_slug": f"tabletop-rl-{name}", "config_text": config_text,
             "train_args": train_args, "bench_args": (["--quick"] if getattr(a, "quick", False) else []),
             "created": _now(), "sessions": []}
    if a.dry_run:
        print(json.dumps({k: v for k, v in state.items() if k != "config_text"}, indent=2))
        return
    save_state(a.root, state)
    start_session(state, a.root, a.account, a.hours, a.accelerator, resume=False)
    print(f"check on it: tabletop-rl kaggle status {name}   keep it going: tabletop-rl kaggle watch {name}")


def cmd_status(a) -> None:
    states = [load_state(a.root, slug(a.run))] if a.run else all_states(a.root)
    if not states:
        print(f"no Kaggle runs in {a.root}")
    for st in states:
        s = st["sessions"][-1] if st["sessions"] else None
        if s is None:
            print(f"{st['run']:<24} not started")
            continue
        kind, raw = kernel_status(account(s["account"]), s["kernel"])
        done = result(st, a.root).get("state", {}) if s.get("fetched") else {}
        steps = f"  {done.get('total_steps', 0):,} of {done.get('max_steps') or '?'} steps" if done else ""
        print(f"{st['run']:<24} session {len(st['sessions'])} on {s['account']}: {raw}{steps}  "
              f"(started {s['started']})")


def cmd_fetch(a) -> None:
    st = load_state(a.root, slug(a.run))
    dest = fetch(st, a.root)
    res = result(st, a.root)
    print(f"downloaded to {dest}")
    if res:
        print(json.dumps(res.get("state", {"exit_code": res.get("exit_code")}), indent=2))


def continue_run(st: dict[str, Any], root: str, user: Optional[str], hours: Optional[float],
                 accelerator: str) -> str:
    """Fetch the finished session and start the next one; returns done | running | failed."""
    s = st["sessions"][-1]
    kind, raw = kernel_status(account(s["account"]), s["kernel"])
    if kind == RUNNING:
        print(f"{st['run']}: session {len(st['sessions'])} is still {raw} on {s['account']}")
        return RUNNING
    fetch(st, root)
    res = result(st, root)
    if st["mode"] == "bench" or finished_training(res):
        print(f"{st['run']} is finished: " + json.dumps(res.get("state", {})))
        return DONE
    stop = res.get("state", {}).get("stop_reason", "")
    if kind == FAILED or res.get("exit_code") not in (0, None) or stop.startswith("error"):
        # A session that hit Kaggle's 12h limit is also reported as failed; carry on if it saved a checkpoint.
        if not (run_dir(root, st["run"]) / "output" / st["run"] / "ckpt_latest.pt").exists() or \
                stop.startswith("error"):
            print(f"{st['run']}: session {len(st['sessions'])} failed ({raw}; stop reason {stop!r}). "
                  f"See {run_dir(root, st['run']) / 'output'}")
            return FAILED
    print(f"{st['run']}: {res.get('state', {}).get('total_steps', '?')} steps so far ({stop or raw}); continuing")
    start_session(st, root, user, hours, accelerator, resume=True)
    return RUNNING


def cmd_continue(a) -> None:
    st = load_state(a.root, slug(a.run))
    if continue_run(st, a.root, a.account, a.hours, a.accelerator) == FAILED:
        sys.exit(1)


def cmd_watch(a) -> None:
    st = load_state(a.root, slug(a.run))
    while True:
        try:
            kind = continue_run(st, a.root, a.account, a.hours, a.accelerator)
        except NoQuota as exc:
            wake = (exc.refresh + dt.timedelta(minutes=10)) if exc.refresh else None
            wait = max(600.0, (wake - dt.datetime.now(dt.timezone.utc)).total_seconds()) if wake else 3600.0
            print(f"{exc}\nwaiting {wait / 3600:.1f}h", flush=True)
            time.sleep(wait)
            continue
        if kind != RUNNING:
            sys.exit(0 if kind == DONE else 1)
        time.sleep(a.interval)


def add_parser(sub) -> None:
    k = sub.add_parser("kaggle", help="Run on Kaggle GPUs over one or more accounts",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ks = k.add_subparsers(dest="kcmd", required=True)

    def common(p, account=True):
        p.add_argument("--root", default=os.path.join("runs", "kaggle"), help="Local state (default runs/kaggle)")
        if account:
            p.add_argument("--account", default=None, help="Use this account instead of the one with most time left")
            p.add_argument("--hours", type=float, default=None,
                           help=f"Session length (default {DEFAULT_HOURS}, capped by the account's GPU time left)")
            p.add_argument("--accelerator", default=ACCELERATOR, help=f"Kaggle machine (default {ACCELERATOR})")

    p = ks.add_parser("add-account", help="Store an account's API token")
    p.add_argument("user", help="Kaggle username")
    p.add_argument("--from-file", default=None, help="Read the token (or kaggle.json) from this file")
    p.set_defaults(kfunc=cmd_add_account)
    ks.add_parser("accounts", help="Each account's weekly GPU hours left").set_defaults(kfunc=cmd_accounts)
    p = ks.add_parser("bench", help="Run `tabletop-rl bench` on a Kaggle GPU")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    common(p)
    p.set_defaults(kfunc=cmd_submit, cmd="bench", force=True)
    p = ks.add_parser("submit", help="Start a training run")
    p.add_argument("config", help="Config file, or a bundled one such as kaggle/alphazero_connect4.yaml")
    p.add_argument("--name", default=None, help="Run name (default: the config's name)")
    p.add_argument("--steps", type=int, default=None, help="Override max_steps")
    p.add_argument("--force", action="store_true", help="Start again even if a run of this name exists")
    p.add_argument("--dry-run", action="store_true")
    common(p)
    p.set_defaults(kfunc=cmd_submit, cmd="submit")
    p = ks.add_parser("status", help="Where each run is")
    p.add_argument("run", nargs="?")
    common(p, account=False)
    p.set_defaults(kfunc=cmd_status)
    p = ks.add_parser("fetch", help="Download a run's outputs")
    p.add_argument("run")
    common(p, account=False)
    p.set_defaults(kfunc=cmd_fetch)
    p = ks.add_parser("continue", help="Fetch a finished session and start the next")
    p.add_argument("run")
    common(p)
    p.set_defaults(kfunc=cmd_continue)
    p = ks.add_parser("watch", help="Keep a run going across sessions and accounts until it finishes")
    p.add_argument("run")
    p.add_argument("--interval", type=float, default=900, help="Seconds between checks (default 900)")
    common(p)
    p.set_defaults(kfunc=cmd_watch)


def main(a) -> None:
    try:
        a.kfunc(a)
    except KaggleError as exc:
        sys.exit(f"error: {exc}")
