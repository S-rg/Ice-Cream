"""How fast is AlphaZero with the games and search on the GPU (``tensor_search=True``)? Measures raw self-play
(no training) at several batch sizes, how much of it is the search, and then real training runs.
For ``tabletop-rl kaggle script``; writes bench.txt and bench.json in the working directory.
Compare with runners/profiling/c4_gpu_profile.py: the CPU search reached 140 decisions/s in one process
and 393/s with three self-play workers on the same Kaggle machine (2x T4, 4 CPUs).

BENCH_DEVICE overrides the device and BENCH_SCALE (default 1) shrinks every size and duration, for a local
smoke test."""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

import torch
from tabletop_games.connect_four import ConnectFour
from tabletop_rl.algos.registry import build_trainer
from tabletop_rl.arena import Arena
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import CNN, ActorCritic, Critic, ValueVector

DEVICE = os.environ.get("BENCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
SCALE = float(os.environ.get("BENCH_SCALE", 1))
BIG = {"encoder": {"type": "cnn", "channels": 128, "res_blocks": 8}}
SIMS = 32


def gpu_util(stop, out):
    while not stop.wait(1.0):
        if shutil.which("nvidia-smi"):
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.split()
            out.append([float(x) for x in r])


def sync():
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()


def raw_selfplay(num_envs, seconds, amp=True):
    tr = build_trainer({"name": "alphazero", "tensor_search": True, "selection": "gumbel", "simulations": SIMS,
                        "num_envs": num_envs}, ConnectFour, seed=0, device=DEVICE, model=BIG, amp=amp)
    sp = tr.tensor_selfplay
    t_search = [0.0]
    inner = sp._search

    def timed():
        sync()
        t = time.time()
        out = inner()
        sync()
        t_search[0] += time.time() - t
        return out

    sp._search = timed
    sp.play(num_envs)  # warm up (kernels, allocator)
    t_search[0] = 0.0
    util, stop = [], threading.Event()
    th = threading.Thread(target=gpu_util, args=(stop, util), daemon=True)
    th.start()
    t0, n, recs = time.time(), 0, 0
    while time.time() - t0 < seconds:
        r, d = sp.play(num_envs)
        n += d
        recs += len(r)
    sync()
    el = time.time() - t0
    stop.set()
    th.join()
    mem = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.startswith("cuda") else 0
    return {"setup": f"raw_selfplay_{num_envs}{'' if amp else '_fp32'}", "decisions_per_s": round(n / el, 1),
            "search_share": round(t_search[0] / el, 3), "moves_per_s": round(n / num_envs / el, 2),
            "records": recs, "gpu_util_pct": [round(sum(u[i] for u in util) / len(util), 1)
                                              for i in range(len(util[0]))] if util else [],
            "gpu_mem_mib": round(mem)}


def training(num_envs, updates, minutes, batch_size=256):
    model = ActorCritic(encoder=CNN(channels=128, res_blocks=8), critic=Critic(heads=[ValueVector()]))
    learner = AlphaZero(model=model, simulations=SIMS, selection="gumbel", tensor_search=True, num_envs=num_envs,
                        rollout_steps=1, updates_per_step=updates, batch_size=batch_size,
                        replay_size=max(50_000, 8 * num_envs * 42))
    out = tempfile.mkdtemp()
    arena = Arena(ConnectFour, learner, name="t", seed=0, max_steps=10**10, ckpt_every=10**10, progress="none")
    util, stop = [], threading.Event()
    th = threading.Thread(target=gpu_util, args=(stop, util), daemon=True)
    th.start()
    res = arena.run(out, device=DEVICE, max_hours=minutes / 60)
    stop.set()
    th.join()
    shutil.rmtree(out, ignore_errors=True)
    return {"setup": f"train_{num_envs}envs_{updates}upd_b{batch_size}", "decisions_per_s":
            round(res.total_steps / res.elapsed_s, 1), "updates": int(res.updates),
            "samples_per_decision": round(updates * batch_size / num_envs, 3),
            "gpu_util_pct": [round(sum(u[i] for u in util) / len(util), 1) for i in range(len(util[0]))]
            if util else []}


def main():
    s = lambda x: max(1, int(x * SCALE))  # noqa: E731
    jobs = [
        lambda: raw_selfplay(s(256), 60 * SCALE),
        lambda: raw_selfplay(s(1024), 60 * SCALE),
        lambda: raw_selfplay(s(4096), 90 * SCALE),
        lambda: raw_selfplay(s(4096), 60 * SCALE, amp=False),
        lambda: raw_selfplay(s(16384), 90 * SCALE),
        # Training: one move of every game per step; samples_per_decision near 1 matches the earlier runs.
        lambda: training(s(1024), 4, 3 * SCALE),
        lambda: training(s(1024), 16, 3 * SCALE, batch_size=64 if SCALE < 1 else 256),
        lambda: training(s(4096), 16, 3 * SCALE, batch_size=64 if SCALE < 1 else 256),
    ]
    results = []
    with open("bench.txt", "w") as rep:
        rep.write(f"device {DEVICE} {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}; "
                  f"{os.cpu_count()} CPUs; {SIMS} gumbel sims, 128x8 CNN\n\n")
        for job in jobs:
            try:
                r = job()
            except Exception as e:  # keep going
                import traceback
                r = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            results.append(r)
            print(json.dumps(r), flush=True)
            rep.write(json.dumps(r) + "\n")
            rep.flush()
            if DEVICE.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
    with open("bench.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
    os._exit(0)
