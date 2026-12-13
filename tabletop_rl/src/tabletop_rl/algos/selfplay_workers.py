"""Self-play in worker processes, for search-heavy trainers (AlphaZero).

Tree search spends most of its time in Python (selection, game steps), which one
process runs on one CPU core however fast the GPU is. With ``num_workers: N`` the
trainer starts ``N`` processes. Each builds its own copy of the trainer, plays and
searches ``num_envs`` games with its own copy of the network (on a GPU when one is
visible: workers are spread over every GPU), and streams finished training records
back. The main process only trains, and sends its new weights out after each
training step. Workers pick up the newest weights before their next rollout, so
their play is at most a step or two behind.

Workers play self-play only: an ``opponents`` provider or snapshot league lives in
the main process and is not shared with them.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import traceback
from typing import Any, Callable, Optional

import numpy as np
import torch


def worker_devices(n: int, device: str = "auto") -> list[str]:
    """Devices for ``n`` workers: spread over the GPUs (``auto``/``cuda``), else ``device``."""
    from tabletop_rl.nn.accel import gpu_count

    g = gpu_count()
    dev = (device or "auto").lower()
    if dev in ("auto", "cuda") and g:
        return [f"cuda:{(i + 1) % g}" for i in range(n)]  # worker i off the trainer's cuda:0 first
    if dev == "auto":
        return ["cpu"] * n
    return [dev] * n


def _tensors(state: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v) for k, v in state.items()}


def _serve(index: int, cls: type, make_game: Callable[[], Any], kwargs: dict[str, Any], device: str, threads: int,
           weights: Any, out: Any) -> None:
    try:
        torch.set_num_threads(max(1, threads))
        tr = cls(make_game, **{**kwargs, "device": device, "num_workers": 0})
        tr.min_replay = 2**62  # never trains: the main process does
        while True:
            state = weights.get()  # block for the first weights, then take the newest available
            while True:
                try:
                    state = weights.get_nowait()
                except queue.Empty:
                    break
            if state is None:
                return
            tr.model.load_state_dict(_tensors(state))
            while True:
                before = tr.collector.total_steps
                tr.collector.collect(tr.rollout_steps, tr.collect_policy(), tr.emit)
                records = tr.replay.drain()
                rets = {p: tr.collector.mean_recent_return(p) for p in range(tr.num_players)}
                out.put(("data", index, records, tr.collector.total_steps - before, rets))
                try:  # newer weights? reload before the next rollout
                    state = weights.get_nowait()
                except queue.Empty:
                    continue
                while True:
                    try:
                        state = weights.get_nowait()
                    except queue.Empty:
                        break
                if state is None:
                    return
                tr.model.load_state_dict(_tensors(state))
    except Exception:  # noqa: BLE001
        out.put(("error", index, traceback.format_exc(), 0, {}))


class SelfPlayWorkers:
    def __init__(self, cls: type, make_game: Callable[[], Any], kwargs: dict[str, Any], num_workers: int,
                 device: str = "auto", threads: Optional[int] = None) -> None:
        import pickle

        try:
            pickle.dumps(make_game)
        except Exception as exc:
            raise ValueError("num_workers needs a picklable game factory (a registered game, a "
                             "'pkg.module:factory' path or a module-level function, not a lambda)") from exc
        ctx = mp.get_context("spawn")  # CUDA cannot be used in forked processes
        self.n = int(num_workers)
        self.out = ctx.Queue(maxsize=4 * self.n)
        self.weights = [ctx.Queue() for _ in range(self.n)]
        threads = threads or max(1, (os.cpu_count() or 2) // (self.n + 1))
        seed = kwargs.get("seed")
        self.procs = []
        for i, dev in enumerate(worker_devices(self.n, device)):
            kw = dict(kwargs, seed=None if seed is None else int(seed) * 1000 + i + 1)
            p = ctx.Process(target=_serve, args=(i, cls, make_game, kw, dev, threads, self.weights[i], self.out),
                            daemon=True)
            p.start()
            self.procs.append(p)
        self.returns: dict[int, float] = {}

    def publish(self, model: torch.nn.Module) -> None:
        """Send the current weights to every worker (they load the newest before their next rollout)."""
        # NumPy, not tensors: torch's queue hooks would pass tensors as shared-memory file
        # descriptors over a socket, which leaks descriptors on long runs and is blocked in sandboxes.
        state = {k: v.detach().to("cpu").numpy().copy() for k, v in model.state_dict().items()}
        for q in self.weights:
            q.put(state)

    def gather(self, min_decisions: int, timeout: float = 600.0) -> tuple[list[Any], int]:
        """Records from the workers, at least ``min_decisions`` decisions' worth."""
        records: list[Any] = []
        decisions = 0
        while decisions < min_decisions:
            try:
                kind, index, payload, n, rets = self.out.get(timeout=timeout)
            except queue.Empty:
                dead = [i for i, p in enumerate(self.procs) if not p.is_alive()]
                raise RuntimeError(f"self-play workers sent nothing for {timeout:.0f}s (dead workers: {dead})")
            if kind == "error":
                self.close()
                raise RuntimeError(f"self-play worker {index} failed:\n{payload}")
            records.extend(payload)
            decisions += int(n)
            self.returns.update({p: r for p, r in rets.items() if r is not None})
        return records, decisions

    def close(self) -> None:
        for q in self.weights:
            try:
                q.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.procs = []

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def mean_returns(workers: SelfPlayWorkers) -> dict[str, float]:
    return {f"p{p}_return": float(np.round(r, 4)) for p, r in sorted(workers.returns.items())}
