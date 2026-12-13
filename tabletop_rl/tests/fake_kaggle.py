"""A stand-in for the ``kaggle`` CLI, for testing ``tabletop-rl kaggle`` without a Kaggle account.

State lives in ``$FAKE_KAGGLE_DIR``: ``quota.json`` ({user: {used, total, refresh}}), ``datasets/USER/SLUG/``
and ``kernels/USER/SLUG/{input,working,status}``. ``kernels push`` runs the job script right away, on CPU,
with only the pushing account's datasets attached, and charges ``$FAKE_KAGGLE_CHARGE`` GPU hours (default:
the session's hours). Datasets and kernels are private: another account touching them is an error.
"""
import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ["FAKE_KAGGLE_DIR"])


def me() -> str:
    cfg = Path(os.environ["KAGGLE_CONFIG_DIR"])
    token = os.environ.get("KAGGLE_API_TOKEN")
    assert token is None or Path(token).parent == cfg, "token from another account's folder"
    assert not os.environ.get("KAGGLE_USERNAME") and not os.environ.get("KAGGLE_KEY")
    return cfg.name


def own(ref: str) -> Path:
    user, slug = ref.split("/")
    if user != me():
        sys.exit(f"403 Forbidden: {me()} cannot use {ref}")
    return Path(user) / slug


def main(argv):
    quota_file = ROOT / "quota.json"
    quota = json.loads(quota_file.read_text())
    cmd = argv[:2]
    if argv[0] == "quota":
        q = quota[me()]
        print("Warning: Looks like you're using an outdated API Version")  # CLI chatter before the CSV
        print("resource,used,remaining,total,refreshAt")
        print(f"GPU,{q['used']:.2f}h,{max(0, q['total'] - q['used']):.2f}h,{q['total']:.2f}h,{q['refresh']}")
    elif cmd == ["datasets", "status"]:
        if not (ROOT / "datasets" / own(argv[2])).exists():
            sys.exit("404 Not Found")
        print("ready")
    elif cmd in (["datasets", "create"], ["datasets", "version"]):
        src = Path(argv[argv.index("-p") + 1])
        meta = json.loads((src / "dataset-metadata.json").read_text())
        dest = ROOT / "datasets" / own(meta["id"])
        if cmd[1] == "create" and dest.exists():
            sys.exit("409 Conflict: dataset exists")
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("dataset-metadata.json"))
    elif cmd == ["kernels", "push"]:
        src = Path(argv[argv.index("-p") + 1])
        meta = json.loads((src / "kernel-metadata.json").read_text())
        assert meta["enable_gpu"] and not meta["enable_internet"] and meta["is_private"]
        assert meta["title"] == meta["id"].split("/")[1]
        k = ROOT / "kernels" / own(meta["id"])
        shutil.rmtree(k, ignore_errors=True)
        (k / "input").mkdir(parents=True)
        for ds in meta["dataset_sources"]:
            shutil.copytree(ROOT / "datasets" / own(ds), k / "input" / ds.split("/")[1])
        job = (src / meta["code_file"]).read_text()
        params = ast.literal_eval(job.splitlines()[0].split("=", 1)[1].strip())
        env = dict(os.environ, TABLETOP_RL_KAGGLE_INPUT=str(k / "input"),
                   TABLETOP_RL_KAGGLE_WORKING=str(k / "working"), TABLETOP_RL_KAGGLE_SKIP_INSTALL="1")
        (k / "job.py").write_text(job)
        (k / "working").mkdir()
        proc = subprocess.run([sys.executable, str(k / "job.py")], env=env, capture_output=True, text=True)
        (k / "log.txt").write_text(proc.stdout + proc.stderr)
        (k / "status").write_text("COMPLETE" if proc.returncode == 0 else "ERROR")
        quota[me()]["used"] += float(os.environ.get("FAKE_KAGGLE_CHARGE", params.get("hours", 0)))
        quota_file.write_text(json.dumps(quota))
        print(f"Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/{meta['id']}")
    elif cmd == ["kernels", "status"]:
        st = (ROOT / "kernels" / own(argv[2]) / "status").read_text()
        print(f'{argv[2]} has status "KernelWorkerStatus.{st}"')
    elif cmd == ["kernels", "output"]:
        k = ROOT / "kernels" / own(argv[2])
        shutil.copytree(k / "working", argv[argv.index("-p") + 1], dirs_exist_ok=True)
        shutil.copy(k / "log.txt", Path(argv[argv.index("-p") + 1]) / f"{argv[2].split('/')[1]}.log")
    else:
        sys.exit(f"fake kaggle: unsupported {argv}")


if __name__ == "__main__":
    main(sys.argv[1:])
