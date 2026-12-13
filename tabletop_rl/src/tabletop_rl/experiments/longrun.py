"""Long-horizon training: an alias for ``run train``.

The checkpointing, resume, CSV logging, periodic evaluation and clean-interrupt
handling that used to live here are now part of the shared pipeline
(:mod:`icecream_rl.experiments.pipeline`), so every training run gets them.
This module accepts exactly the same options as ``run train`` and is kept so
existing commands keep working::

    python -m icecream_rl.experiments.longrun \\
        src/icecream_rl/experiments/configs/mappo_4p_hetero.yaml \\
        --steps 20000000 --max-hours 12

    # resume whatever that run reached
    python -m icecream_rl.experiments.longrun <same config> --resume

See the README for every option.
"""

from __future__ import annotations

import argparse

from icecream_rl.experiments.pipeline import (  # noqa: F401  (re-exported)
    ACTION_FAMILIES,
    CsvLog,
    StopFlag,
    action_family,
    add_train_arguments,
    evaluate,
    install_signal_handlers,
    log_action_mix,
    policy_agents,
    run_from_args,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Long-horizon training run (same options as `run train`)."
    )
    add_train_arguments(ap)
    run_from_args(ap.parse_args())


if __name__ == "__main__":
    main()
