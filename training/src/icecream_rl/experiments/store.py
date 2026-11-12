"""Experiment configuration store and checkpoint loaders."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from icecream_rl.algos.base import check_flat_obs_version
import yaml

from icecream import ACTION_LAYOUT_VERSION, INFOSET_SCHEMA_VERSION
from icecream_rl.agents.base import Agent
from icecream_rl.agents.neural import NeuralAgent
from icecream_rl.models.base import PolicyNet
from icecream_rl.models.registry import MODEL_REGISTRY, build_model

# Model class names -> registry names, for checkpoints whose manifest does not
# record a buildable model config (older PPO checkpoints).
LEGACY_MODEL_NAMES = {
    "FlatMLPPolicyNet": "flat_mlp",
    "GRUFlatPolicyNet": "gru_flat",
    "LSTMFlatPolicyNet": "lstm_flat",
    "ComposedPolicyNet": "composed",
    "DeepSetsGRU": "deepsets_gru",
    "RelationalGNNPolicyNet": "relational_gnn",
    "SlotTransformerGRU": "slot_transformer_gru",
}


def load_config(path: str) -> dict[str, Any]:
    """Load an experiment YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_ckpt_spec(spec: str) -> tuple[str, Optional[int]]:
    """Split ``path``, ``path#seat2`` or ``path#2`` into (path, seat)."""
    if "#" not in spec:
        return spec, None
    path, frag = spec.rsplit("#", 1)
    frag = frag.strip().lower()
    if frag.startswith("seat"):
        frag = frag[4:]
    if not frag.isdigit():
        raise ValueError(
            f"Bad seat selector '#{spec.rsplit('#', 1)[1]}' in '{spec}'; "
            "use #seat<N> or #<N>"
        )
    return path, int(frag)


@dataclass
class CheckpointInfo:
    """What a checkpoint holds, without building any model."""

    path: str
    algo_name: str
    model_name: str
    num_policies: int
    total_steps: int
    rules_hash: Optional[str]
    model_cfgs: list[Optional[dict[str, Any]]] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)


def _read(path: str, device: str = "cpu") -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device)
    if not isinstance(ckpt, dict) or "manifest" not in ckpt:
        raise ValueError(f"{path} is not an icecream_rl checkpoint (no manifest)")
    return ckpt


def _policy_cfgs(ckpt: dict[str, Any]) -> list[Optional[dict[str, Any]]]:
    """The model config for each policy in a checkpoint, or None if unrecorded."""
    per_seat = ckpt.get("models_state_dict")
    n = len(per_seat) if per_seat else 1
    seat_cfgs = ckpt.get("seat_model_cfgs")
    if seat_cfgs and len(seat_cfgs) == n:
        return list(seat_cfgs)
    cfg = ckpt["manifest"].get("config")
    if isinstance(cfg, dict) and cfg.get("name") in MODEL_REGISTRY:
        return [cfg] * n
    return [None] * n


# Algorithms whose playable policy is stochastic: sample from it by default.
# QPG/RPG/RM/NeuRD policies are mixed strategies too; Boltzmann DQN always samples.
STOCHASTIC_ALGOS = {
    "nfsp": 1.0, "cfr": 1.0, "qpg": 1.0, "rpg": 1.0, "rm": 1.0, "neurd": 1.0,
    "os_mccfr": 1.0, "es_mccfr": 1.0, "deep_cfr": 1.0, "escher": 1.0,
    "cfr_full": 1.0, "cfr_plus": 1.0, "dcfr": 1.0,
}
TABLE_ALGOS = ("cfr", "tabular_q", "os_mccfr", "es_mccfr", "cfr_full", "cfr_plus", "dcfr")
# Table algorithms whose checkpoint holds a CFR-style average-policy table.
AVERAGE_POLICY_TABLE_ALGOS = ("cfr", "os_mccfr", "es_mccfr", "cfr_full", "cfr_plus", "dcfr")


def default_temperature(algo_name: Optional[str]) -> float:
    return STOCHASTIC_ALGOS.get(str(algo_name), 0.0)


def checkpoint_info(path: str) -> CheckpointInfo:
    ckpt = _read(path)
    m = ckpt["manifest"]
    cfgs = [None] if m.get("algo_name") in TABLE_ALGOS else _policy_cfgs(ckpt)
    return CheckpointInfo(
        path=path,
        algo_name=m.get("algo_name", "ppo"),
        model_name=m.get("model_name", "?"),
        num_policies=len(cfgs),
        total_steps=int(m.get("total_steps", 0)),
        rules_hash=m.get("rules_hash"),
        model_cfgs=cfgs,
        manifest=m,
    )


def _legacy_model(manifest: dict[str, Any]) -> PolicyNet:
    """Best-effort rebuild for checkpoints that recorded no model config."""
    model_name = manifest["model_name"]
    reg_name = LEGACY_MODEL_NAMES.get(model_name, model_name.lower())
    if reg_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Cannot rebuild model '{model_name}' from this checkpoint: no model "
            "config was recorded and the class is not in the model registry."
        )
    params = set(inspect.signature(MODEL_REGISTRY[reg_name]).parameters)
    recorded = dict(manifest.get("config") or {})
    # Older PPO manifests stored the recurrent width as d_rnn.
    if "d_rnn" in recorded and "d_rnn" not in params and "hidden_dim" in params:
        recorded["hidden_dim"] = recorded.pop("d_rnn")
    return build_model(reg_name, **{k: v for k, v in recorded.items() if k in params})


def load_policy_states(path: str) -> list[dict[str, Any]]:
    """The network weights of every policy in a checkpoint, in seat order."""
    ckpt = _read(path)
    if ckpt["manifest"].get("algo_name") in TABLE_ALGOS:
        raise ValueError(f"{path} holds tables, not network weights")
    per_seat = ckpt.get("models_state_dict")
    return list(per_seat) if per_seat else [ckpt["model_state_dict"]]


def _load_table_agent(ckpt: dict[str, Any], temperature: float) -> Agent:
    import numpy as np

    from icecream_rl.agents.tabular import CFRPolicyAgent, TabularQAgent

    m = ckpt["manifest"]
    if m["algo_name"] in AVERAGE_POLICY_TABLE_ALGOS:
        table = {k: np.array(v) for k, v in ckpt["tables"]["average_policy"].items()}
        return CFRPolicyAgent(table, int(m["hparams"]["num_actions"]), temperature=temperature)
    from icecream_rl.algos.tabular_q import table_from_lists

    agent = TabularQAgent(epsilon=0.0)
    agent.q_table = table_from_lists(ckpt["tables"]["q"])
    return agent


def load_agent_checkpoint(
    ckpt_path: str,
    device: str = "cpu",
    seat: Optional[int] = None,
    temperature: Optional[float] = None,
) -> Agent:
    """Rebuild a playable agent from a checkpoint.

    ``ckpt_path`` may end in ``#seat<N>`` (or ``#<N>``) to pick one policy from
    a per-seat checkpoint; ``seat`` does the same and wins if both are given.
    Without either, seat 0 is used. The model is rebuilt from the config
    recorded in the checkpoint, so a 4-player policy comes back with its
    4-player action space. ``temperature`` defaults to 1 (sampling) for
    algorithms whose policy is a mixed strategy (NFSP, CFR) and 0 (greedy)
    otherwise. CFR and tabular-Q checkpoints come back as table agents.
    """
    path, spec_seat = parse_ckpt_spec(ckpt_path)
    if seat is None:
        seat = spec_seat if spec_seat is not None else 0

    ckpt = _read(path, device)
    manifest = ckpt["manifest"]
    check_flat_obs_version(manifest)
    if manifest["action_layout_version"] != ACTION_LAYOUT_VERSION:
        raise ValueError(
            f"Checkpoint action layout version {manifest['action_layout_version']} "
            f"does not match current {ACTION_LAYOUT_VERSION}"
        )
    if manifest["infoset_schema_version"] != INFOSET_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint infoset schema version {manifest['infoset_schema_version']} "
            f"does not match current {INFOSET_SCHEMA_VERSION}"
        )

    if temperature is None:
        temperature = default_temperature(manifest.get("algo_name"))
    if manifest.get("algo_name") in TABLE_ALGOS:
        if seat != 0:
            raise ValueError(f"{path} holds one policy (seat 0); seat {seat} does not exist")
        return _load_table_agent(ckpt, temperature)

    per_seat = ckpt.get("models_state_dict")
    n = len(per_seat) if per_seat else 1
    if not 0 <= seat < n:
        raise ValueError(
            f"{path} holds {n} polic{'y' if n == 1 else 'ies'} "
            f"(seat 0{'' if n == 1 else f'..{n - 1}'}); seat {seat} does not exist"
        )
    state = per_seat[seat] if per_seat else ckpt["model_state_dict"]

    cfg = _policy_cfgs(ckpt)[seat]
    model = build_model(cfg) if cfg is not None else _legacy_model(manifest)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise ValueError(
            f"Weights in {path} (seat {seat}) do not fit the rebuilt "
            f"{manifest['model_name']}: {exc}"
        ) from exc
    if manifest.get("algo_name") == "boltzmann_dqn":
        from icecream_rl.algos.boltzmann_dqn import BoltzmannQAgent

        prev = build_model(cfg) if cfg is not None else _legacy_model(manifest)
        prev.load_state_dict(ckpt["prev_models_state_dict"][seat])
        eta = float((manifest.get("hparams") or {}).get("eta", 1.0))
        return BoltzmannQAgent(model, prev, eta=eta, device=device)
    return NeuralAgent(model=model, temperature=temperature, device=device)


def check_agent_fits(agent: Any, rules: Any) -> None:
    """Raise ValueError if a trained agent's action space does not match ``rules``.

    Flat-layout networks and table policies are built for one player count and
    slot count; token models size by capacity and are not checked.
    """
    import inspect

    from icecream import ActionLayout

    need = ActionLayout(rules.num_players, rules.max_slots).total_actions
    model = getattr(agent, "model", None)
    if model is None:
        have = getattr(agent, "num_actions", None)
        if have is not None and have != need:
            raise ValueError(
                f"table policy is for a {have}-action game, but these rules have "
                f"{need} actions ({rules.num_players} players, {rules.max_slots} slots)"
            )
        return
    layout = getattr(model, "layout", None)
    if layout is None:
        return
    if "num_players" not in inspect.signature(type(model).__init__).parameters:
        return
    if layout.total_actions != need:
        raise ValueError(
            f"policy was trained for {layout.num_players} players / {layout.max_slots} "
            f"slots ({layout.total_actions} actions), but these rules need "
            f"{rules.num_players} players / {rules.max_slots} slots ({need} actions)"
        )
