"""Observation spaces, and turning lists of observations into batched tensors.

A game describes what each player observes with a space. Networks pick their
encoders from it, and the library batches observations with :func:`collate`.

- :class:`Box`: a fixed-shape numeric array (a board plane stack, a feature vector).
- :class:`Discrete`: one integer in ``[0, n)``.
- :class:`Entities`: a variable-size set of things (cards, units, pieces), padded
  to ``max_n`` rows of ``feat_dim`` features with a validity mask. A game may also
  give ``action_map``: for each entity and each of ``num_pointer_actions`` kinds of
  action, the flat action index that acts on that entity (or -1). Pointer heads
  use it to score entities directly.
- :class:`Dict`: named sub-spaces.

Batched observations are tensors, or (nested) dicts of tensors. The helpers
:func:`index_obs`, :func:`cat_obs` and :func:`obs_to` work on either.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence, Union

import numpy as np


class _LazyTorch:
    """torch, imported on first use: defining or checking a game does not need it."""

    def __getattr__(self, name: str) -> Any:
        import torch as _torch

        globals()["torch"] = _torch
        return getattr(_torch, name)


torch: Any = _LazyTorch()


class Space:
    """Base class of observation spaces."""

    def zeros(self) -> Any:
        raise NotImplementedError

    def contains(self, obs: Any) -> bool:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class Box(Space):
    shape: tuple[int, ...]
    dtype: str = "float32"
    low: float = -np.inf
    high: float = np.inf

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(s) for s in self.shape))

    def zeros(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=self.dtype)

    def contains(self, obs: Any) -> bool:
        a = np.asarray(obs)
        return a.shape == self.shape

    def describe(self) -> dict[str, Any]:
        return {"type": "box", "shape": list(self.shape), "dtype": self.dtype}


@dataclass(frozen=True)
class Discrete(Space):
    n: int

    def zeros(self) -> int:
        return 0

    def contains(self, obs: Any) -> bool:
        return 0 <= int(obs) < self.n

    def describe(self) -> dict[str, Any]:
        return {"type": "discrete", "n": self.n}


@dataclass(frozen=True)
class Entities(Space):
    max_n: int
    feat_dim: int
    num_pointer_actions: int = 0

    def zeros(self) -> dict[str, np.ndarray]:
        out = {
            "features": np.zeros((self.max_n, self.feat_dim), dtype=np.float32),
            "mask": np.zeros((self.max_n,), dtype=bool),
        }
        if self.num_pointer_actions:
            out["action_map"] = np.full((self.max_n, self.num_pointer_actions), -1, dtype=np.int64)
        return out

    def contains(self, obs: Any) -> bool:
        if not isinstance(obs, Mapping) or "features" not in obs or "mask" not in obs:
            return False
        f, m = np.asarray(obs["features"]), np.asarray(obs["mask"])
        ok = f.shape == (self.max_n, self.feat_dim) and m.shape == (self.max_n,)
        if self.num_pointer_actions:
            am = np.asarray(obs.get("action_map", np.zeros(0)))
            ok = ok and am.shape == (self.max_n, self.num_pointer_actions)
        return ok

    def describe(self) -> dict[str, Any]:
        return {
            "type": "entities",
            "max_n": self.max_n,
            "feat_dim": self.feat_dim,
            "num_pointer_actions": self.num_pointer_actions,
        }


@dataclass(frozen=True)
class Dict(Space):
    spaces: Mapping[str, Space] = field(default_factory=dict)

    def zeros(self) -> dict[str, Any]:
        return {k: s.zeros() for k, s in self.spaces.items()}

    def contains(self, obs: Any) -> bool:
        return isinstance(obs, Mapping) and all(
            k in obs and s.contains(obs[k]) for k, s in self.spaces.items()
        )

    def describe(self) -> dict[str, Any]:
        return {"type": "dict", "spaces": {k: s.describe() for k, s in self.spaces.items()}}

    def __hash__(self) -> int:  # Mapping fields are not hashable by default
        return hash(tuple(sorted((k, hash(v)) for k, v in self.spaces.items())))


def flat_dim(space: Space) -> int:
    """Width of the flattened vector for a Box / Discrete / Dict of those."""
    if isinstance(space, Box):
        return int(np.prod(space.shape))
    if isinstance(space, Discrete):
        return int(space.n)
    if isinstance(space, Dict):
        return sum(flat_dim(s) for s in space.spaces.values())
    if isinstance(space, Entities):
        extra = space.max_n
        return space.max_n * space.feat_dim + extra
    raise TypeError(f"Cannot flatten space {space!r}")


def flatten_batch(space: Space, obs: Any) -> torch.Tensor:
    """Flatten a batched observation to ``[B, flat_dim(space)]`` floats."""
    if isinstance(space, Box):
        return obs.reshape(obs.shape[0], -1).float()
    if isinstance(space, Discrete):
        return torch.nn.functional.one_hot(obs.long(), space.n).float()
    if isinstance(space, Dict):
        return torch.cat([flatten_batch(s, obs[k]) for k, s in space.spaces.items()], dim=-1)
    if isinstance(space, Entities):
        f = obs["features"].float()
        m = obs["mask"].float()
        return torch.cat([(f * m.unsqueeze(-1)).reshape(f.shape[0], -1), m], dim=-1)
    raise TypeError(f"Cannot flatten space {space!r}")


def flatten_one(space: Space, obs: Any) -> np.ndarray:
    """Flatten one (unbatched) observation to a float32 vector."""
    t = flatten_batch(space, collate(space, [obs]))
    return t[0].numpy()


ObsBatch = Any  # a torch.Tensor or a dict of them


def collate(space: Space, items: Sequence[Any], device: Union[str, torch.device] = "cpu") -> ObsBatch:
    """Stack a list of observations of ``space`` into a batched tensor (tree)."""
    if isinstance(space, Box):
        arr = np.stack([np.asarray(x, dtype=space.dtype) for x in items]) if items else np.zeros((0, *space.shape), dtype=space.dtype)
        return torch.as_tensor(arr, device=device)
    if isinstance(space, Discrete):
        return torch.as_tensor(np.asarray([int(x) for x in items], dtype=np.int64), device=device)
    if isinstance(space, Entities):
        keys = ["features", "mask"] + (["action_map"] if space.num_pointer_actions else [])
        z = space.zeros()
        return {
            k: torch.as_tensor(
                np.stack([np.asarray(x[k]) for x in items]) if items else z[k][None][:0], device=device
            )
            for k in keys
        }
    if isinstance(space, Dict):
        return {k: collate(s, [x[k] for x in items], device) for k, s in space.spaces.items()}
    raise TypeError(f"Unknown space {space!r}")


def batch_size(obs: ObsBatch) -> int:
    if isinstance(obs, torch.Tensor):
        return int(obs.shape[0])
    for v in obs.values():
        return batch_size(v)
    return 0


def index_obs(obs: ObsBatch, idx: Any) -> ObsBatch:
    """Rows ``idx`` of a batched observation."""
    if isinstance(obs, torch.Tensor):
        return obs[idx]
    return {k: index_obs(v, idx) for k, v in obs.items()}


def cat_obs(parts: Sequence[ObsBatch]) -> ObsBatch:
    if isinstance(parts[0], torch.Tensor):
        return torch.cat(list(parts), dim=0)
    return {k: cat_obs([p[k] for p in parts]) for k in parts[0]}


def obs_to(obs: ObsBatch, device: Union[str, torch.device]) -> ObsBatch:
    if isinstance(obs, torch.Tensor):
        return obs.to(device)
    return {k: obs_to(v, device) for k, v in obs.items()}


def space_from_dict(d: Mapping[str, Any]) -> Space:
    """Inverse of ``Space.describe`` (used when rebuilding models from checkpoints)."""
    t = d["type"]
    if t == "box":
        return Box(tuple(d["shape"]), d.get("dtype", "float32"))
    if t == "discrete":
        return Discrete(int(d["n"]))
    if t == "entities":
        return Entities(int(d["max_n"]), int(d["feat_dim"]), int(d.get("num_pointer_actions", 0)))
    if t == "dict":
        return Dict({k: space_from_dict(v) for k, v in d["spaces"].items()})
    raise ValueError(f"Unknown space type {t!r}")
