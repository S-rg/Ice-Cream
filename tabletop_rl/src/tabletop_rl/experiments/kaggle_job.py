"""The script a Kaggle kernel runs (``tabletop-rl kaggle`` pushes it with a ``PARAMS = {...}`` line in front).

It installs the tabletop-rl and game wheels from the attached dataset (Internet is off), restores the run directory
from a ``run.tar`` when continuing a run, then runs ``tabletop-rl bench`` or ``tabletop-rl train`` into
``/kaggle/working``, whose contents Kaggle keeps as the kernel's output. Standard library only: it runs
before the package is installed.
"""
import glob
import json
import os
import subprocess
import sys
import tarfile
import time

PARAMS = globals().get("PARAMS", {})
INPUT = os.environ.get("TABLETOP_RL_KAGGLE_INPUT", "/kaggle/input")
WORKING = os.environ.get("TABLETOP_RL_KAGGLE_WORKING", "/kaggle/working")


def run(cmd, log=None):
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = open(log, "a", encoding="utf-8") if log else None
    for line in proc.stdout:
        sys.stdout.write(line)
        if out:
            out.write(line)
    proc.wait()
    if out:
        out.close()
    return proc.returncode


def find(pattern):
    hits = sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True))
    return hits[-1] if hits else None


def main():
    start = time.time()
    os.makedirs(WORKING, exist_ok=True)
    result = {"params": PARAMS, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))}

    if not os.environ.get("TABLETOP_RL_KAGGLE_SKIP_INSTALL"):
        wheel = find("tabletop_rl-*.whl")
        if wheel is None:
            sys.exit(f"no tabletop_rl wheel under {INPUT}: is the wheel dataset attached?")
        wheels = sorted(glob.glob(os.path.join(os.path.dirname(wheel), "*.whl")))  # and the game packages
        # --no-deps: numpy, torch, PyYAML and tqdm come with Kaggle's image, and Internet is off.
        if run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", *wheels]) != 0:
            sys.exit("installing the wheels failed")
    run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]) if _has("nvidia-smi") else None
    cli = [sys.executable, "-m", "tabletop_rl.experiments.run"]

    if PARAMS.get("mode") == "bench":
        code = run(cli + ["bench"] + PARAMS.get("bench_args", []), log=os.path.join(WORKING, "bench.txt"))
    else:
        name = PARAMS["run"]
        out = os.path.join(WORKING, name)
        resume = False
        if PARAMS.get("resume"):
            tar = find("run.tar")
            if tar is None:
                sys.exit(f"continuing {name}: no run.tar under {INPUT}")
            with tarfile.open(tar) as t:
                t.extractall(WORKING)
            resume = os.path.exists(os.path.join(out, "ckpt_latest.pt"))
            print(f"restored {name} from {tar}" + ("" if resume else " (no checkpoint in it: starting afresh)"))
        config = os.path.join(WORKING, "config.yaml")
        with open(config, "w", encoding="utf-8") as f:
            f.write(PARAMS["config_text"])
        cmd = cli + ["train", config, "--out", out, "--progress", "log",
                     "--max-hours", str(PARAMS["hours"])] + PARAMS.get("train_args", [])
        code = run(cmd + (["--resume"] if resume else []))
        state = os.path.join(out, "state.json")
        if os.path.exists(state):
            with open(state, encoding="utf-8") as f:
                result["state"] = json.load(f)

    result.update(exit_code=code, hours=round((time.time() - start) / 3600, 3))
    with open(os.path.join(WORKING, "job_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result.get("state", {"exit_code": code})), flush=True)
    sys.exit(code)


def _has(prog):
    return any(os.access(os.path.join(d, prog), os.X_OK) for d in os.environ.get("PATH", "").split(os.pathsep))


if __name__ == "__main__":
    main()
