"""Device selection and mixed precision, shared by every trainer.

- ``resolve_device("auto")`` picks ``cuda`` when a GPU is visible, else ``cpu``.
  ``"cuda"`` with several GPUs means ``cuda:0``; ``cuda:N`` picks one.
- On CUDA, cuDNN autotuning and TF32 matmuls are switched on (fast convolutions and
  linear layers; harmless for RL-sized networks).
- :class:`Precision` wraps autocast and gradient scaling. ``amp="auto"`` turns fp16
  autocast on for CUDA and off elsewhere (CPU autocast is slower for small networks).
  Inference under :meth:`Precision.infer` and updates under :meth:`Precision.step`
  then run in half precision with dynamic loss scaling.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterable, Optional, Union

import torch

_configured: set[str] = set()


def resolve_device(device: Union[str, torch.device, None] = "auto") -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    else:
        name = (device or "auto").lower()
        if name == "auto":
            name = "cuda" if torch.cuda.is_available() else "cpu"
        if name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {device!r} requested but no CUDA GPU is visible to torch")
        dev = torch.device(name)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", 0)
    if dev.type == "cuda" and "cuda" not in _configured:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        _configured.add("cuda")
    return dev


def gpu_count() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


class Precision:
    """Autocast + loss scaling for one trainer (no-ops when disabled)."""

    def __init__(self, device: torch.device, amp: Union[bool, str] = "auto") -> None:
        if amp == "auto":
            amp = device.type == "cuda"
        self.enabled = bool(amp) and device.type == "cuda"
        self.device = device
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.enabled)

    def infer(self) -> Any:
        """Context for forward passes without gradients."""
        if not self.enabled:
            return torch.no_grad()
        stack = contextlib.ExitStack()
        stack.enter_context(torch.no_grad())
        stack.enter_context(torch.autocast("cuda", dtype=torch.float16))
        return stack

    def autocast(self) -> Any:
        """Context for forward passes that will be backpropagated."""
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=torch.float16)

    def step(self, loss: torch.Tensor, optimizer: torch.optim.Optimizer, params: Iterable[torch.nn.Parameter],
             max_grad_norm: Optional[float] = None) -> None:
        """Backward, unscale, clip, step and update the scale."""
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        if max_grad_norm:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(params), max_grad_norm)
        self.scaler.step(optimizer)
        self.scaler.update()

    def state_dict(self) -> dict[str, Any]:
        return self.scaler.state_dict() if self.enabled else {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.enabled and state:
            self.scaler.load_state_dict(state)


@contextlib.contextmanager
def eval_mode(model: torch.nn.Module):
    """Put ``model`` in eval mode for the block, restoring its mode after, without walking
    the module tree when it is already in eval mode (that walk is costly in search loops)."""
    was = model.training
    if was:
        model.eval()
    try:
        yield model
    finally:
        if was:
            model.train()
