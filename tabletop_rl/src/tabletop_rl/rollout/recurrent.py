"""Forward pass over a rollout buffer that carries recurrent memory through time.

During a rollout a recurrent policy acts with the memory it has built up over
the game so far. The update has to evaluate it the same way: a pass that gives
every decision a blank memory scores a different function from the one that
chose the actions (so the PPO ratio is off before the first gradient step) and
never trains the memory at all.

:func:`sequence_forward` replays each trajectory in order. A trajectory is the
decisions that share a ``key`` (one seat of one environment), in buffer order.
Its first decision, and every decision that starts a new game, begins from the
memory recorded at collection time (``Transition.state``); every other
decision receives the memory the network produces *now* for the decision
before it, so gradients flow back through the memory for the length of the
trajectory inside the buffer (truncated backpropagation through time).

Trajectories are stepped together, one decision of each per model call, so an
update costs as many calls as the longest trajectory has decisions.
"""

from __future__ import annotations

from typing import Any, Hashable, Optional, Sequence

import numpy as np
import torch

from tabletop_rl.core.spaces import index_obs
from tabletop_rl.nn.base import PolicyNet, PolicyOutput
from tabletop_rl.rollout.buffer import Transition


def _rows(obs: Any, idx: torch.Tensor) -> Any:
    return index_obs(obs, idx)


def sequence_forward(
    model: PolicyNet,
    obs: Any,
    masks: torch.Tensor,
    privileged: Optional[torch.Tensor],
    transitions: Sequence[Transition],
    keys: Optional[Sequence[Hashable]] = None,
) -> PolicyOutput:
    """Evaluate ``model`` on every transition, with memory carried along each trajectory.

    ``obs``, ``masks`` and ``privileged`` are batched in the order of
    ``transitions``. ``keys`` names each transition's trajectory and defaults
    to its ``env_idx``. The result is in the same order; its ``state`` is None.

    A feed-forward model (no recorded memory), or a buffer without trajectory
    keys, is evaluated in a single call.
    """
    n = len(transitions)
    if keys is None:
        keys = [tr.env_idx for tr in transitions]
    if n == 0 or any(tr.state is None for tr in transitions) or any(k is None for k in keys):
        return model(obs, state=None, mask=masks, privileged=privileged)

    device = masks.device
    stored = torch.as_tensor(
        np.stack([tr.state for tr in transitions]), dtype=torch.float32, device=device
    )

    groups: dict[Hashable, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    # Longest first: the trajectories still running at step t are then a prefix
    # of those running at step t - 1, and so are their rows of carried memory.
    seqs = sorted(groups.values(), key=len, reverse=True)

    order: list[int] = []
    logits: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    vvals: list[torch.Tensor] = []
    aux: dict[str, list[torch.Tensor]] = {}
    has_value = True
    has_values = True
    carried: Optional[torch.Tensor] = None

    for t in range(len(seqs[0])):
        active = [s for s in seqs if len(s) > t]
        idx = [s[t] for s in active]
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
        h = stored[idx_t]
        if t > 0 and carried is not None:
            # A decision that follows the end of a game starts from the memory
            # recorded for it (a fresh one); the rest continue the trajectory.
            fresh = torch.as_tensor(
                [bool(transitions[s[t - 1]].done) for s in active],
                dtype=torch.bool, device=device,
            )
            h = torch.where(fresh.unsqueeze(1), h, carried[: len(active)].to(h.dtype))  # fp16 under autocast

        out: PolicyOutput = model(
            _rows(obs, idx_t), h, masks[idx_t],
            privileged=privileged[idx_t] if privileged is not None else None,
        )
        carried = out.state
        order.extend(idx)
        logits.append(out.logits)
        if out.value is None:
            has_value = False
        else:
            values.append(out.value)
        if out.values is None:
            has_values = False
        else:
            vvals.append(out.values)
        for name, tensor in out.aux.items():
            aux.setdefault(name, []).append(tensor)

    # Back to buffer order.
    inverse = torch.empty(n, dtype=torch.long, device=device)
    inverse[torch.as_tensor(order, dtype=torch.long, device=device)] = torch.arange(n, device=device)
    return PolicyOutput(
        logits=torch.cat(logits, dim=0)[inverse],
        value=torch.cat(values, dim=0)[inverse] if has_value else None,
        values=torch.cat(vvals, dim=0)[inverse] if has_values and vvals else None,
        aux={
            name: torch.cat(parts, dim=0)[inverse]
            for name, parts in aux.items()
            if len(parts) == len(logits)
        },
        state=None,
    )


def trajectory_minibatches(
    keys: Sequence[Hashable],
    num_minibatches: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Split buffer indices into shuffled minibatches of whole trajectories.

    Decisions sharing a key stay together (and in buffer order) so that
    :func:`sequence_forward` can still carry recurrent memory along each one.
    A ``None`` key makes that decision a trajectory of its own.
    """
    groups: dict[Hashable, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(("__solo__", i) if k is None else k, []).append(i)
    seqs = list(groups.values())
    perm = rng.permutation(len(seqs))
    n_mb = max(1, min(int(num_minibatches), len(seqs)))
    return [
        np.sort(np.concatenate([np.asarray(seqs[j], dtype=np.int64) for j in chunk]))
        for chunk in np.array_split(perm, n_mb)
        if len(chunk) > 0
    ]


def approx_kl(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor) -> torch.Tensor:
    """Low-variance estimator of KL(old || new) (Schulman's k3)."""
    log_ratio = new_logprobs - old_logprobs
    return ((torch.exp(log_ratio) - 1.0) - log_ratio).mean()
