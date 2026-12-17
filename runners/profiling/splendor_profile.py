"""Where does Splendor AlphaZero training spend its time? First times the game's own methods (the calls the search
makes once per simulation) and the tensor game's batched ones, then runs a few AlphaZero setups (CPU search, and
GPU search with ``tensor_search``) for a short while each and reports decisions per
second, GPU and CPU use, and a cProfile breakdown of the main process. Meant for
``tabletop-rl kaggle script runners/profiling/splendor_profile.py``; writes profile.txt and profile.json in the
working directory.

PROFILE_MINUTES (default 1.5) sets each setup's length; PROFILE_ONLY=a,b runs a subset; PROFILE_DEVICE overrides
the device (cpu for a local smoke test)."""
import cProfile
import functools
import json
import os
import pstats
import shutil
import subprocess
import tempfile
import threading
import time
import timeit

import numpy as np
import torch
from tabletop_games.splendor import Splendor
from tabletop_rl.arena import Arena
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import MLP, ActorCritic, Critic, ValueVector

MINUTES = float(os.environ.get("PROFILE_MINUTES", 1.5))
DEVICE = os.environ.get("PROFILE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
ONLY = [s for s in os.environ.get("PROFILE_ONLY", "").split(",") if s]

NET = ActorCritic(encoder=MLP(hidden=[256, 256]), critic=Critic(heads=[ValueVector()]))


def az(**kw):
    return AlphaZero(model=NET, simulations=kw.pop("simulations", 32), selection="gumbel", temperature_moves=10,
                     batch_size=512, min_replay=2_000, **kw)


def arena(players, learner):
    return Arena(functools.partial(Splendor, num_players=players), learner, name=f"splendor{players}p", seed=0,
                 max_steps=10**10, ckpt_every=10**10, progress="none")


SETUPS = {
    "az_2p": lambda: arena(2, az(num_envs=64)),
    "az_4p": lambda: arena(4, az(num_envs=64)),
    "az_2p_3workers": lambda: arena(2, az(num_envs=64, num_workers=3)),
    "az_4p_3workers": lambda: arena(4, az(num_envs=64, num_workers=3)),
    "az_2p_tensor_4096": lambda: arena(2, az(num_envs=4096, tensor_search=True)),
    "az_4p_tensor_1024": lambda: arena(4, az(num_envs=1024, tensor_search=True)),
    "az_4p_tensor_4096": lambda: arena(4, az(num_envs=4096, tensor_search=True)),
}


# Kaggle ships only this file, so the sampler and grouping are copied from c4_gpu_profile.py.
GROUPS = [  # cProfile time by where it was spent, first match wins
    ("search (MCTS tree)", ("tabletop_rl/search",)),
    ("game rules", ("tabletop_games", "games/splendor", "tabletop_rl/core/game", "tabletop_rl/core/vec")),
    ("backward + optimizer", ("autograd", "torch/optim", "grad_scaler", "clip_grad")),
    ("network forward", ("torch/nn", "torch/_tensor", "tabletop_rl/nn", "built-in method torch.", "conv2d", "linear")),
    ("waiting on workers / IPC", ("connection.py", "select", "selectors", "queue.py", "threading.py", "_recv", "poll",
                                  "acquire", "posix.read", "posix.write", "Pickler", "Unpickler")),
    ("numpy (mostly called by the game)", ("numpy", "built-in method numpy", "method 'astype'", "method 'copy'")),
    ("rollout + algorithm code", ("tabletop_rl/rollout", "tabletop_rl/algos", "tabletop_rl/opponents")),
    ("observation collate", ("tabletop_rl/core/spaces",)),
]


class Sampler(threading.Thread):
    """GPU utilisation and memory (nvidia-smi) and whole-machine CPU use, once a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.gpu, self.mem, self.cpu, self.stop = [], [], [], threading.Event()

    @staticmethod
    def _cpu():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return v[3] + v[4], sum(v)

    def run(self):
        idle0, tot0 = self._cpu()
        while not self.stop.wait(1.0):
            if shutil.which("nvidia-smi"):
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                rows = [[float(x) for x in line.split(",")] for line in out.strip().splitlines() if line]
                self.gpu.append([r[0] for r in rows])
                self.mem.append([r[1] for r in rows])
            idle, tot = self._cpu()
            if tot > tot0:
                self.cpu.append(100.0 * (1 - (idle - idle0) / (tot - tot0)))
            idle0, tot0 = idle, tot

    def summary(self):
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        per_gpu = [mean([g[i] for g in self.gpu]) for i in range(len(self.gpu[0]))] if self.gpu else []
        mem = [max(m[i] for m in self.mem) for i in range(len(self.mem[0]))] if self.mem else []
        return {"gpu_util_pct": [round(x, 1) for x in per_gpu], "gpu_mem_peak_mib": mem,
                "cpu_util_pct": round(mean(self.cpu), 1), "cpus": os.cpu_count()}


def grouped(prof):
    st = pstats.Stats(prof)
    total = sum(v[2] for v in st.stats.values())  # tottime
    groups = {g: 0.0 for g, _ in GROUPS}
    groups["other"] = 0.0
    top = []
    for (file, line, fn), (cc, nc, tt, ct, callers) in st.stats.items():
        key = f"{file}:{fn}"
        for g, pats in GROUPS:
            if any(p in key for p in pats):
                groups[g] += tt
                break
        else:
            groups["other"] += tt
        top.append((tt, f"{os.path.basename(file)}:{line} {fn}"))
    top.sort(reverse=True)
    return ({g: round(100 * t / total, 1) for g, t in groups.items() if t > 0},
            [(round(100 * t / total, 1), name) for t, name in top[:12]])


def game_bench(players):
    """Microseconds per call of each method the search uses, over positions from random games."""
    rng = np.random.default_rng(0)
    positions, lengths = [], []
    t0 = time.perf_counter()
    for i in range(30):
        g = Splendor(players)
        g.reset(i)
        n = 0
        while not g.is_terminal():
            if n % 7 == 0:
                positions.append(g.clone())
            g.step(int(rng.choice(np.flatnonzero(g.legal_mask()))))
            n += 1
        lengths.append(n)
    random_games_s = (time.perf_counter() - t0) / 30
    actions = [int(rng.choice(np.flatnonzero(p.legal_mask()))) for p in positions]

    def per_call(fn, reps=3):
        t = min(timeit.repeat(fn, number=1, repeat=reps))
        return round(1e6 * t / len(positions), 1)

    def step_all():
        for p, a in zip(positions, actions):
            p.clone().step(a)

    clone_us = per_call(lambda: [p.clone() for p in positions])
    return {
        "players": players,
        "positions": len(positions),
        "mean_game_length": round(float(np.mean(lengths)), 1),
        "random_game_ms": round(1e3 * random_games_s, 2),
        "us_per_call": {
            "clone": clone_us,
            "determinize": per_call(lambda: [p.determinize(p.current_player(), rng) for p in positions]),
            "legal_mask": per_call(lambda: [p.legal_mask() for p in positions]),
            "step (excl. clone)": round(per_call(step_all) - clone_us, 1),
            "observation": per_call(lambda: [p.observation(p.current_player()) for p in positions]),
            "returns": per_call(lambda: [p.returns() for p in positions]),
        },
    }


def tensor_bench(players, batch, moves=60):
    """Milliseconds per batched call of the tensor game on DEVICE, over ``moves`` random moves from the start."""
    tg = Splendor(players).tensor_game()
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    sync = torch.cuda.synchronize if DEVICE.startswith("cuda") else (lambda: None)
    st = tg.init(batch, DEVICE, generator=gen)
    times = {"legal_mask": 0.0, "observation": 0.0, "determinize": 0.0, "step": 0.0}
    for i in range(moves + 5):  # the first 5 warm up
        t = {}
        sync(); t0 = time.perf_counter()
        mask = tg.legal_mask(st)
        sync(); t["legal_mask"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tg.observation(st)
        sync(); t["observation"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tg.determinize(st, gen)
        sync(); t["determinize"] = time.perf_counter() - t0
        act = torch.multinomial(mask.float() + 1e-9 * (~mask.any(1, keepdim=True)), 1, generator=gen).squeeze(1)
        t0 = time.perf_counter()
        st, _, _ = tg.step(st, act)
        sync(); t["step"] = time.perf_counter() - t0
        if i >= 5:
            for k in times:
                times[k] += t[k]
    ms = {k: round(1e3 * v / moves, 3) for k, v in times.items()}
    per_sim = ms["step"] + ms["legal_mask"] + ms["observation"]  # what the search does per simulation step
    return {"players": players, "batch": batch, "ms_per_call": ms,
            "game_steps_per_s": round(batch / (per_sim / 1e3))}


def run_setup(name, make):
    obj = make()
    out = tempfile.mkdtemp(prefix=name + "_")
    samp, prof = Sampler(), cProfile.Profile()
    samp.start()
    t0 = time.time()
    prof.enable()
    try:
        res = obj.run(out, device=DEVICE, max_hours=MINUTES / 60)
    finally:
        prof.disable()
        samp.stop.set()
        samp.join()
    groups, top = grouped(prof)
    shutil.rmtree(out, ignore_errors=True)
    return {"setup": name, "elapsed_s": round(res.elapsed_s, 1), "wall_s": round(time.time() - t0, 1),
            "decisions": int(res.total_steps),
            "decisions_per_s": round(res.total_steps / max(res.elapsed_s, 1e-9), 1),
            **samp.summary(), "main_process_time": groups, "top_functions": top}


def main():
    results = []
    with open("profile.txt", "w") as rep:
        rep.write(f"device {DEVICE}; {torch.cuda.device_count()} GPU(s) "
                  f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}; "
                  f"{os.cpu_count()} CPUs; {MINUTES} min per setup\n\n")
        for players in (2, 4):
            r = {"setup": f"game_bench_{players}p", **game_bench(players)}
            results.append(r)
            rep.write(json.dumps(r, indent=1) + "\n\n")
            rep.flush()
            print(json.dumps(r), flush=True)
        for players, batch in ((2, 4096), (4, 1024), (4, 4096)):
            r = {"setup": f"tensor_bench_{players}p_{batch}", **tensor_bench(players, batch)}
            results.append(r)
            rep.write(json.dumps(r, indent=1) + "\n\n")
            rep.flush()
            print(json.dumps(r), flush=True)
        for n in [n for n in SETUPS if not ONLY or n in ONLY]:
            print(f"=== {n}", flush=True)
            try:
                r = run_setup(n, SETUPS[n])
            except Exception as e:  # keep going: one broken setup should not lose the rest
                import traceback
                r = {"setup": n, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
            results.append(r)
            rep.write(json.dumps(r, indent=1) + "\n\n")
            rep.flush()
            print(json.dumps({k: r.get(k) for k in ("setup", "decisions_per_s", "gpu_util_pct", "cpu_util_pct",
                                                     "main_process_time", "error")}), flush=True)
    with open("profile.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
    os._exit(0)  # self-play workers can outlive a setup and keep the (paid) session alive
