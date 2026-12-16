"""Where does Connect Four training spend its time on a GPU? Runs several setups for a few minutes each and
reports decisions per second, GPU and CPU use, and (for the setups that run in one process) a cProfile
breakdown. Meant for ``tabletop-rl kaggle script runners/profiling/c4_gpu_profile.py``; writes profile.txt
and profile.json in the working directory.

PROFILE_MINUTES (default 4) sets each setup's length; PROFILE_ONLY=a,b runs a subset; PROFILE_DEVICE
overrides the device (cpu for a local smoke test)."""
import cProfile
import json
import os
import pstats
import shutil
import subprocess
import tempfile
import threading
import time

import torch
from tabletop_games.connect_four import ConnectFour
from tabletop_rl.arena import Arena, League
from tabletop_rl.learners import A2C, DQN, NFSP, PPO, QPG, RM, RPG, AlphaZero, NeuRD
from tabletop_rl.models import CNN, ActorCritic, Critic, Q, ValueVector
from tabletop_rl.players import MCTS, Minimax, Random

MINUTES = float(os.environ.get("PROFILE_MINUTES", 4))
DEVICE = os.environ.get("PROFILE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
ONLY = [s for s in os.environ.get("PROFILE_ONLY", "").split(",") if s]
BUDGET_MIN = float(os.environ.get("PROFILE_BUDGET_MIN", 70))  # stop starting setups after this long

BIG, SMALL = CNN(channels=128, res_blocks=8), CNN(channels=64, res_blocks=4)
AZ_MODEL = ActorCritic(encoder=BIG, critic=Critic(heads=[ValueVector()]))
AZ_SMALL = ActorCritic(encoder=SMALL, critic=Critic(heads=[ValueVector()]))
PV = ActorCritic(encoder=SMALL)
QNET = ActorCritic(encoder=SMALL, critic=Critic(heads=[Q()]))
ANCHORS = [Random(), Minimax(depth=4), MCTS(simulations=100)]
LEAGUE_OPTS = dict(budget_per_learner=10**9, num_envs=64, steps_per_round=32, snapshot_every=50,
                   max_snapshots_per_learner=4, anchor_seat_prob=0.15, snapshot_seat_prob=0.25,
                   checkpoint_every=10**6, parallel=True, seed=0)


def az(**kw):
    return AlphaZero(model=kw.pop("model", AZ_MODEL), simulations=32, selection="gumbel", **kw)


def arena(name, learner):
    return Arena(ConnectFour, learner, name=name, seed=0, max_steps=10**10, ckpt_every=10**10, progress="none")


def full_league():
    learners = {"alphazero": az(), "ppo": PPO(model=PV), "a2c": A2C(model=PV), "dqn": DQN(model=QNET),
                "nfsp": NFSP(model=QNET), "qpg": QPG(model=PV), "rpg": RPG(model=PV), "rm": RM(model=PV),
                "neurd": NeuRD(model=PV)}
    return League(ConnectFour, learners, anchors=ANCHORS, name="full", **LEAGUE_OPTS)


SETUPS = {
    # one model, self-play
    "az_selfplay": lambda: arena("az", az(num_envs=64)),
    "az_selfplay_256envs": lambda: arena("az", az(num_envs=256)),
    "az_selfplay_3workers": lambda: arena("az", az(num_envs=64, num_workers=3)),
    "az_small_net": lambda: arena("az", az(num_envs=64, model=AZ_SMALL)),
    "ppo_selfplay": lambda: arena("ppo", PPO(model=PV, num_envs=64)),
    "ppo_selfplay_256envs": lambda: arena("ppo", PPO(model=PV, num_envs=256)),
    # leagues
    "league_az_only": lambda: League(ConnectFour, {"alphazero": az()}, anchors=ANCHORS, name="az_only", **LEAGUE_OPTS),
    "league_full_9": full_league,
}

GROUPS = [  # cProfile time by where it was spent, first match wins
    ("search (MCTS tree)", ("tabletop_rl/search",)),
    ("game rules", ("tabletop_games", "tabletop_rl/core/game", "tabletop_rl/core/vec")),
    ("backward + optimizer", ("autograd", "torch/optim", "grad_scaler", "clip_grad")),
    ("network forward", ("torch/nn", "torch/_tensor", "tabletop_rl/nn", "built-in method torch.", "conv2d", "linear")),
    ("waiting on workers / IPC", ("connection.py", "select", "selectors", "queue.py", "threading.py", "_recv", "poll",
                                  "acquire", "posix.read", "posix.write", "Pickler", "Unpickler")),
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


def run_setup(name, make):
    obj = make()
    out = tempfile.mkdtemp(prefix=name + "_")
    samp = Sampler()
    prof = cProfile.Profile()
    samp.start()
    t0 = time.time()
    prof.enable()
    try:
        if isinstance(obj, Arena):
            res = obj.run(out, device=DEVICE, max_hours=MINUTES / 60)
            per = {obj.name: int(res.total_steps)}
            elapsed = res.elapsed_s
        else:
            res = obj.run(out, device=DEVICE, max_hours=MINUTES / 60)
            with open(os.path.join(out, "state.json")) as f:
                st = json.load(f)
            per = {k: int(v.get("decisions", 0)) for k, v in st["learners"].items()}
            elapsed = res.elapsed_s
    finally:
        prof.disable()
        samp.stop.set()
        samp.join()
    wall = time.time() - t0
    groups, top = grouped(prof)
    r = {"setup": name, "elapsed_s": round(elapsed, 1), "wall_s": round(wall, 1),
         "decisions": per, "decisions_per_s": {k: round(v / max(elapsed, 1e-9), 1) for k, v in per.items()},
         "total_decisions_per_s": round(sum(per.values()) / max(elapsed, 1e-9), 1),
         **samp.summary(), "main_process_time": groups, "top_functions": top}
    shutil.rmtree(out, ignore_errors=True)
    return r


def main():
    start = time.time()
    results = []
    names = [n for n in SETUPS if not ONLY or n in ONLY]
    with open("profile.txt", "w") as rep:
        rep.write(f"device {DEVICE}; {torch.cuda.device_count()} GPU(s) "
                  f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}; "
                  f"{os.cpu_count()} CPUs; {MINUTES} min per setup\n\n")
        for n in names:
            if (time.time() - start) / 60 > BUDGET_MIN:
                rep.write(f"skipped {n}: over the {BUDGET_MIN} min budget\n")
                continue
            print(f"=== {n}", flush=True)
            try:
                r = run_setup(n, SETUPS[n])
            except Exception as e:  # keep going: one broken setup should not lose the rest
                import traceback
                r = {"setup": n, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
            results.append(r)
            rep.write(json.dumps(r, indent=1) + "\n\n")
            rep.flush()
            print(json.dumps({k: r.get(k) for k in ("setup", "total_decisions_per_s", "decisions_per_s",
                                                     "gpu_util_pct", "cpu_util_pct", "main_process_time",
                                                     "error")}), flush=True)
    with open("profile.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
    # Self-play worker processes a setup started can outlive it and keep the interpreter (and a paid GPU
    # session) alive; everything is written, so leave now.
    os._exit(0)
