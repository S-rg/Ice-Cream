"""A short (about 7 minutes) comparison of the GPU self-play speedups: a second GPU, CUDA graphs, the
evaluation cache, and a training run with mirror augmentation. Also checks that the graph search gives the same
answers as the plain one, and splits a move's GPU time between the network and the rest of the search.
Every setup uses the fp16, batch-norm-folded, channels_last inference copy (fast_inference) unless named
"_plain". Same setting as c4_tensor_bench.py (4096 games, 32 Gumbel simulations, 128x8 CNN), whose single-GPU numbers
were 1,359 decisions/s self-play and 1,175/s training. Writes speedups.txt and speedups.json.

BENCH_DEVICE=cpu and BENCH_SCALE<1 shrink it for a local smoke test (graph and GPU parts are skipped)."""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import traceback

import torch
from tabletop_games.connect_four import ConnectFour
from tabletop_rl.algos.registry import build_trainer
from tabletop_rl.arena import Arena
from tabletop_rl.learners import AlphaZero
from tabletop_rl.models import CNN, ActorCritic, Critic, ValueVector
from tabletop_rl.search import batched

DEVICE = os.environ.get("BENCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CUDA = DEVICE.startswith("cuda")
SCALE = float(os.environ.get("BENCH_SCALE", 1))
GAMES = max(8, int(4096 * SCALE))
SECONDS = 30 * SCALE
ONLY = [x for x in os.environ.get("BENCH_ONLY", "").split(",") if x]  # run just these setups (and the training)
BIG = {"encoder": {"type": "cnn", "channels": 128, "res_blocks": 8}}
SIMS = 32
ONE = ["cuda:0"] if CUDA else ["cpu"]
ALL = "auto" if CUDA else ["cpu", "cpu"]


def sync():
    if CUDA:
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


class GpuUse:
    def __enter__(self):
        self.util, self.stop = [], threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def _run(self):
        while not self.stop.wait(1.0):
            if shutil.which("nvidia-smi"):
                r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.split()
                self.util.append([float(x) for x in r])

    def __exit__(self, *a):
        self.stop.set()
        self.th.join()

    def mean(self):
        u = self.util
        return [round(sum(x[i] for x in u) / len(u), 1) for i in range(len(u[0]))] if u else []


def trainer(**kw):
    cfg = {"name": "alphazero", "tensor_search": True, "selection": "gumbel", "simulations": SIMS, "num_envs": GAMES}
    return build_trainer({**cfg, **kw}, ConnectFour, seed=0, device=DEVICE, model=BIG)


def selfplay(name, **kw):
    tr = trainer(**kw)
    sp = tr.tensor_selfplay
    sp.play(GAMES)  # warm up: kernels, allocator, and (with cuda_graphs) the first plain search
    sp.play(GAMES)  # with cuda_graphs: this one records the graphs
    sync()
    with GpuUse() as gpu:
        t0, n = time.time(), 0
        while time.time() - t0 < SECONDS:
            n += sp.play(GAMES)[1]
        sync()
        el = time.time() - t0
    r = {"setup": name, "decisions_per_s": round(n / el, 1), "moves_timed": n // GAMES, "gpu_util_pct": gpu.mean(),
         "devices": [str(d) for d in sp.devices]}
    r.update({k: v for k, v in sp.return_metrics().items() if k == "eval_cache_hit_rate"})
    return r


def graph_check():
    """The same search with and without CUDA graphs, same root noise: the answers must agree."""
    tr = trainer(selfplay_devices=ONE)
    shard = tr.tensor_selfplay.shards[0]
    for _ in range(3):  # play a few moves so the positions are not all empty boards
        shard.play(shard.num_games, 8, 1.0, tr.tensor_selfplay.recent)
    st = shard.state
    g = torch.Generator(device=shard.device).manual_seed(0)
    gumbel = -torch.log(-torch.log(torch.rand(shard.num_games, 7, device=shard.device, generator=g).clamp(1e-20, 1)))
    model = batched.GameModel(shard.game, shard._net)
    plain = batched.BatchedSearch(model, shard.num_games, SIMS, "gumbel", device=shard.device, value_scale=1.0)
    graph = batched.BatchedSearch(model, shard.num_games, SIMS, "gumbel", device=shard.device, value_scale=1.0,
                                  cuda_graphs=True)
    a = plain.run(st, gumbel=gumbel)
    graph.run(st, gumbel=gumbel)  # plain warm-up
    b = graph.run(st, gumbel=gumbel)  # recorded and replayed
    return {"setup": "graph_check", "graphs_recorded": len(graph._graphs),
            "visits_equal_frac": round(float((a.visit_counts == b.visit_counts).all(-1).float().mean()), 4),
            "actions_equal_frac": round(float((a.action == b.action).float().mean()), 4),
            "max_weight_diff": float((a.action_weights - b.action_weights).abs().max())}


def gpu_split():
    """One move's GPU time, and the time of the same number of network calls alone."""
    tr = trainer(selfplay_devices=ONE)
    sp = tr.tensor_selfplay
    sp.play(GAMES)
    shard = sp.shards[0]
    sync()
    t = time.time()
    sp.play(GAMES)
    sync()
    move = time.time() - t
    obs = shard.game.observation(shard.state)
    mask = shard.game.legal_mask(shard.state) | shard.game.done(shard.state)[:, None]
    shard._net(obs, mask)
    sync()
    t = time.time()
    for _ in range(SIMS + 1):  # the root and one leaf per simulation
        shard._net(obs, mask)
    sync()
    net = time.time() - t
    out = {"setup": "gpu_split", "move_s": round(move, 3), "network_alone_s": round(net, 3),
           "network_share": round(net / move, 3)}
    if CUDA:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            sp.play(GAMES)
            sync()
        rows = []
        for e in prof.key_averages():
            t_us = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
            if t_us:
                rows.append((t_us, e.key[:70], e.count))
        rows.sort(reverse=True)
        total = sum(r[0] for r in rows) or 1
        out["kernel_time_s"] = round(total / 1e6, 3)
        out["top_kernels"] = [(round(100 * t / total, 1), k, c) for t, k, c in rows[:15]]
    return out


def training(name, minutes, **kw):
    model = ActorCritic(encoder=CNN(channels=128, res_blocks=8), critic=Critic(heads=[ValueVector()]))
    learner = AlphaZero(model=model, simulations=SIMS, selection="gumbel", tensor_search=True, num_envs=GAMES,
                        rollout_steps=1, updates_per_step=16, batch_size=256 if SCALE >= 1 else 16,
                        replay_size=max(50_000, 8 * GAMES * 42), **kw)
    out = tempfile.mkdtemp()
    arena = Arena(ConnectFour, learner, name="t", seed=0, max_steps=10**10, ckpt_every=10**10, progress="none")
    with GpuUse() as gpu:
        res = arena.run(out, device=DEVICE, max_hours=minutes / 60)
    shutil.rmtree(out, ignore_errors=True)
    return {"setup": name, "decisions_per_s": round(res.total_steps / res.elapsed_s, 1), "train_steps": int(res.updates),
            "gpu_util_pct": gpu.mean()}


def main():
    results = []
    best = {}

    def record(r):
        results.append(r)
        print(json.dumps(r), flush=True)
        rep.write(json.dumps(r) + "\n")
        rep.flush()

    with open("speedups.txt", "w") as rep:
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if CUDA else []
        rep.write(f"device {DEVICE} {names}; {GAMES} games, {SIMS} gumbel sims, 128x8 CNN, {SECONDS:.0f}s each\n\n")
        jobs = [("one_gpu_plain", lambda: selfplay("one_gpu_plain", selfplay_devices=ONE, fast_inference=False)),
                ("one_gpu", lambda: selfplay("one_gpu", selfplay_devices=ONE)),
                ("two_gpus_plain", lambda: selfplay("two_gpus_plain", selfplay_devices=ALL, fast_inference=False)),
                ("two_gpus", lambda: selfplay("two_gpus", selfplay_devices=ALL)),
                ("one_gpu_cache", lambda: selfplay("one_gpu_cache", selfplay_devices=ONE, eval_cache=22)),
                ("two_gpus_cache", lambda: selfplay("two_gpus_cache", selfplay_devices=ALL, eval_cache=22)),
                ("gpu_split", gpu_split)]
        if CUDA:
            jobs += [("graph_check", graph_check),
                     ("one_gpu_graphs", lambda: selfplay("one_gpu_graphs", selfplay_devices=ONE, cuda_graphs=True)),
                     ("two_gpus_graphs", lambda: selfplay("two_gpus_graphs", selfplay_devices=ALL, cuda_graphs=True))]
        for name, job in jobs:
            if ONLY and name not in ONLY:
                continue
            try:
                r = job()
            except Exception as e:  # keep going: one broken setup should not lose the rest
                r = {"setup": name, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            record(r)
            if "decisions_per_s" in r:
                best[name] = r["decisions_per_s"]
            if CUDA:
                torch.cuda.empty_cache()
        # Train with the fastest self-play setup measured in this run.
        pick = max(best, key=best.get) if best else "one_gpu"
        opts = {"selfplay_devices": ALL if pick.startswith("two") else ONE, "cuda_graphs": "graphs" in pick,
                "eval_cache": 22 if "cache" in pick else 0, "fast_inference": "plain" not in pick}
        try:
            r = training(f"train_{pick}_mirror", 1.5 * SCALE if SCALE < 1 else 1.5, symmetry_augment=True, **opts)
        except Exception as e:
            r = {"setup": "train", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        record(r)
    with open("speedups.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
    os._exit(0)
