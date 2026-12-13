"""Models package exporting PolicyNet, PolicyOutput, registries, and zoo models."""

from icecream_rl.models.base import PolicyNet, PolicyOutput, assemble_flat_logits
from icecream_rl.models.encoders.deepsets import DeepSetsEncoder
from icecream_rl.models.encoders.gnn import RelationalGNNEncoder
from icecream_rl.models.heads.pointer import FactoredPointerHeads
from icecream_rl.models.memory.lstm import LSTMMemory
from icecream_rl.models.registry import MODEL_REGISTRY, build_model, register_model
from icecream_rl.models.zoo.composed import ComposedPolicyNet
from icecream_rl.models.zoo.deepsets_gru import DeepSetsGRU
from icecream_rl.models.zoo.dmc_mlp import DMCPolicyNet
from icecream_rl.models.zoo.flat_models import FlatMLPPolicyNet, GRUFlatPolicyNet
from icecream_rl.models.zoo.lstm_flat import LSTMFlatPolicyNet
from icecream_rl.models.zoo.relational_gnn import RelationalGNNPolicyNet
from icecream_rl.models.zoo.slot_transformer_gru import SlotTransformerGRU

__all__ = [
    "PolicyNet",
    "PolicyOutput",
    "assemble_flat_logits",
    "register_model",
    "build_model",
    "MODEL_REGISTRY",
    "SlotTransformerGRU",
    "FlatMLPPolicyNet",
    "GRUFlatPolicyNet",
    "LSTMFlatPolicyNet",
    "DeepSetsGRU",
    "DMCPolicyNet",
    "RelationalGNNPolicyNet",
    "RelationalGNNEncoder",
    "DeepSetsEncoder",
    "FactoredPointerHeads",
    "LSTMMemory",
    "ComposedPolicyNet",
]
