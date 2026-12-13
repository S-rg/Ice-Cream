"""``tabletop-rl bench``: how fast training runs on this machine, piece by piece.

Run it on the machine you will train on (a Kaggle GPU notebook, say)::

    !tabletop-rl bench                  # every check, about 3-5 minutes
    !tabletop-rl bench --quick          # smaller budgets, under a minute
    !tabletop-rl bench --game my_board_game --small-game my_card_game

``--game`` (default ``connect_four``) is a board game with image-like observations, used for the CNN,
PPO and AlphaZero timings; ``--small-game`` (default ``kuhn_poker``) is a small hidden-information game
for the algorithms that need one (MAPPO's centralised critic, NFSP, Deep CFR). Both come from an installed
game package.

It reports the hardware, then times:

- ``forward`` / ``train``: the network alone, at several batch sizes, in fp32 and fp16
  (on CUDA): where the GPU stops getting faster with bigger batches.
- ``ppo``: PPO decisions per second on ``--game``, at several ``num_envs``.
- ``alphazero``: AlphaZero decisions per second, with 0 and ``N`` self-play workers.

and checks the GPU code paths (fp16 autocast, loss scaling, a checkpoint saved on GPU and
loaded on CPU), so a problem shows up here rather than hours into a run.
"""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Callable

import numpy as np
import torch


def _cnn(channels: int = 64, blocks: int = 5) -> dict[str, Any]:
    return {"encoder": {"type": "cnn", "channels": channels, "res_blocks": blocks},
            "critic": {"encoder": "shared", "heads": [{"type": "value_vector"}]}}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timeit(fn: Callable[[], Any], device: torch.device, min_time: float) -> float:
    fn()
    _sync(device)
    n, t0 = 0, time.perf_counter()
    while True:
        fn()
        n += 1
        if time.perf_counter() - t0 >= min_time:
            break
    _sync(device)
    return (time.perf_counter() - t0) / n


def hardware() -> list[str]:
    from tabletop_rl.nn.accel import gpu_count

    lines = [f"python {platform.python_version()}, torch {torch.__version__}, {os.cpu_count()} CPU cores"]
    for i in range(gpu_count()):
        p = torch.cuda.get_device_properties(i)
        lines.append(f"cuda:{i} {p.name}, {p.total_memory / 2**30:.1f} GB, compute {p.major}.{p.minor}")
    if not gpu_count():
        lines.append("no CUDA GPU visible: everything below runs on CPU")
    return lines


def bench_network(device: torch.device, quick: bool, game_id: str) -> list[str]:
    from tabletop_rl.core.registry import make
    from tabletop_rl.core.spaces import collate
    from tabletop_rl.nn import ModelSpec, build_model
    from tabletop_rl.nn.accel import Precision

    game = make(game_id)
    spec = ModelSpec.from_game(game.spec)
    model = build_model(_cnn(), spec).to(device)
    obs1 = game.observation(0)
    mask1 = game.legal_mask()
    lines = []
    modes = [False, True] if device.type == "cuda" else [False]
    for amp in modes:
        prec = Precision(device, amp)
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        for b in ([64, 512] if quick else [32, 128, 512, 2048]):
            obs = collate(spec.obs_space, [obs1] * b, device)
            masks = torch.as_tensor(np.stack([mask1] * b), device=device)
            model.eval()

            def fwd():
                with prec.infer():
                    model(obs, None, masks)

            def step():
                model.train()
                with prec.autocast():
                    out = model(obs, None, masks)
                loss = out.logits.float().logsumexp(-1).mean() + out.values.float().pow(2).mean()
                prec.step(loss, opt, model.parameters(), 1.0)

            tf = _timeit(fwd, device, 0.3 if quick else 1.0)
            tt = _timeit(step, device, 0.3 if quick else 1.0)
            lines.append(f"  {'fp16' if amp else 'fp32'} batch {b:5d}: forward {b / tf:10,.0f} states/s   "
                         f"train {b / tt:10,.0f} states/s")
    return lines


def _rate(trainer: Any, budget: int) -> float:
    trainer.train_step()
    s0, t0 = trainer.total_steps, time.perf_counter()
    while trainer.total_steps - s0 < budget:
        trainer.train_step()
    return (trainer.total_steps - s0) / (time.perf_counter() - t0)


def bench_ppo(device: str, quick: bool, game_id: str) -> list[str]:
    from tabletop_rl.algos import build_trainer
    from tabletop_rl.core.registry import game_factory

    mk = game_factory(game_id)
    out = []
    for envs in ([64, 256] if quick else [64, 256, 1024]):
        tr = build_trainer({"name": "ppo", "num_envs": envs, "rollout_steps": 32}, mk, seed=0, device=device,
                           model={"encoder": {"type": "cnn", "channels": 64, "res_blocks": 5}})
        r = _rate(tr, envs * 32 * (2 if quick else 4))
        out.append(f"  num_envs {envs:5d}: {r:10,.0f} decisions/s")
    return out


def bench_alphazero(device: str, quick: bool, workers: int, game_id: str) -> list[str]:
    from tabletop_rl.algos import build_trainer
    from tabletop_rl.core.registry import game_factory

    mk = game_factory(game_id)
    out = []
    for nw in sorted({0, workers}):
        tr = build_trainer({"name": "alphazero", "num_envs": 64, "rollout_steps": 8, "simulations": 32,
                            "selection": "gumbel", "num_workers": nw, "min_replay": 512}, mk, seed=0,
                           device=device, model=_cnn())
        try:
            r = _rate(tr, 1000 if quick else 4000)
        finally:
            tr.close()
        out.append(f"  num_workers {nw}: {r:8,.0f} decisions/s  ({r * 32:,.0f} searched states/s)")
    return out


def check_gpu_paths(device: str, board: str, small: str) -> list[str]:
    """Train briefly on the device with fp16, save, reload on CPU, play: catches device mix-ups."""
    import tempfile

    from tabletop_rl.agents import build_agent
    from tabletop_rl.algos import build_trainer
    from tabletop_rl.arena import evaluate
    from tabletop_rl.core.registry import game_factory

    out = []
    cases = [("ppo", board, {"num_envs": 8, "rollout_steps": 8}, {"encoder": {"type": "cnn"}}),
             ("mappo", small, {"num_envs": 8, "rollout_steps": 8}, {}),
             ("ppo", small, {"num_envs": 8, "rollout_steps": 8}, {"memory": {"type": "gru"}}),
             ("alphazero", board, {"num_envs": 4, "simulations": 4, "min_replay": 8, "batch_size": 8}, {}),
             ("dqn", board, {"num_envs": 8, "replay_memory_init_size": 16, "batch_size": 8}, {}),
             ("nfsp", small, {"num_envs": 8, "batch_size": 8, "min_buffer_size_to_learn": 8}, {}),
             ("deep_cfr", small, {"num_traversals": 4, "batch_size_advantage": 8, "batch_size_strategy": 8}, {})]
    with tempfile.TemporaryDirectory() as d:
        for algo, game, kw, model in cases:
            mk = game_factory(game)
            try:
                tr = build_trainer({"name": algo, **kw}, mk, seed=0, device=device, model=model or None)
                for _ in range(3):
                    tr.train_step()
                path = os.path.join(d, f"{algo}.pt")
                tr.save_checkpoint(path)
                n = mk().spec.num_players
                evaluate(mk, [build_agent(f"ckpt:{path}")] + ["random"] * (n - 1), deals=2)
                out.append(f"  ok    {algo} on {game} (amp {tr.precision.enabled})")
            except Exception as exc:  # noqa: BLE001
                out.append(f"  FAIL  {algo} on {game}: {exc!r}")
    return out


def run(device: str = "auto", quick: bool = False, workers: int = 0, game: str = "connect_four",
        small_game: str = "kuhn_poker") -> None:
    from tabletop_rl.nn.accel import resolve_device

    dev = resolve_device(device)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)

    def section(title: str, fn: Callable[[], list[str]]) -> None:
        print(title, flush=True)
        t0 = time.perf_counter()
        for line in fn():
            print(line, flush=True)
        print(f"  ({time.perf_counter() - t0:.0f}s)\n", flush=True)

    section("hardware", hardware)
    section(f"GPU code paths on {dev}", lambda: check_gpu_paths(str(dev), game, small_game))
    section(f"network on {dev} ({game} CNN, 64 channels x 5 res blocks)", lambda: bench_network(dev, quick, game))
    section(f"ppo on {dev} ({game})", lambda: bench_ppo(str(dev), quick, game))
    section(f"alphazero on {dev} ({game}, 32 simulations, gumbel)",
            lambda: bench_alphazero(str(dev), quick, workers, game))
