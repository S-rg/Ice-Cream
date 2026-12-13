"""Small building blocks shared by encoders and heads."""

from __future__ import annotations

from typing import Sequence

import torch.nn as nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh, "elu": nn.ELU}


def activation(name: str) -> nn.Module:
    try:
        return ACTIVATIONS[name.lower()]()
    except KeyError:
        raise ValueError(f"Unknown activation {name!r}; choose from {sorted(ACTIVATIONS)}") from None


def mlp(
    in_dim: int,
    hidden: Sequence[int] | int,
    out_dim: int | None = None,
    act: str = "relu",
    dropout: float = 0.0,
    layer_norm: bool = False,
) -> nn.Sequential:
    """``in -> hidden... -> out`` with activations between layers (none after ``out``).

    With ``out_dim=None`` the last hidden layer is the output (activated).
    """
    if isinstance(hidden, int):
        hidden = [hidden]
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(activation(act))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    if out_dim is not None:
        layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)
