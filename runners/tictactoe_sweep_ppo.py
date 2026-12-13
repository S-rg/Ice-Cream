"""Random search over PPO hyperparameters on tic-tac-toe, built on the PPO runner.

    python runners/tictactoe_sweep_ppo.py [TRIALS] [STEPS]
"""

import random
import sys

from tabletop_rl.arena import evaluate
from tabletop_rl.models import MLP

from tictactoe_ppo import arena as base

SPACE = {
    "lr": [3e-4, 1e-3, 3e-3],
    "c_e": [0.0, 0.01, 0.03],
    "hidden": [[64, 64], [128, 128], [256]],
}


def main(trials: int = 4, steps: int = 20_000, seed: int = 0) -> None:
    rng = random.Random(seed)
    results = []
    for t in range(trials):
        p = {k: rng.choice(v) for k, v in SPACE.items()}
        learner = base.learner.replace(lr=p["lr"], c_e=p["c_e"], model=MLP(hidden=p["hidden"]))
        arena = type(base)(base.game, learner, name=f"trial{t + 1}", seed=seed, max_steps=steps,
                           opponents=base.opponents, progress="none", ckpt_every=0)
        print(f"\n--- Trial {t + 1}/{trials}: {p}")
        arena.run(None)
        res = evaluate(base.game, [arena.agents()[0], "random"], deals=20, seed=42)
        score = float(res.win_rate[0])
        print(f"Trial {t + 1}: win rate against random {score:.3f}")
        results.append((score, t + 1, p))
    print("\n| rank | trial | win rate | parameters |\n|---:|---:|---:|:---|")
    for rank, (score, t, p) in enumerate(sorted(results, key=lambda r: -r[0]), 1):
        print(f"| {rank} | {t} | {score:.3f} | " + ", ".join(f"{k}={v}" for k, v in p.items()) + " |")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
