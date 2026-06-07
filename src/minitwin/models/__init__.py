"""Models for MiniTwinLab plus a small factory for the deep ones."""

from typing import Dict

import torch.nn as nn

from minitwin.models.baseline import BaselineModel, build_baseline_features
from minitwin.models.multimodal_attention import MultimodalCrossAttention
from minitwin.models.temporal_transformer import TemporalTransformer
from minitwin.models.utils import count_parameters, enable_dropout

__all__ = [
    "BaselineModel",
    "build_baseline_features",
    "TemporalTransformer",
    "MultimodalCrossAttention",
    "build_model",
    "build_model_from_checkpoint",
    "count_parameters",
    "enable_dropout",
]


def build_model(kind: str, meta: Dict, model_cfg) -> nn.Module:
    """Construct a deep model by name.

    ``kind`` is either "temporal" (the temporal transformer) or "multimodal" (the
    cross-attention model). The baseline is not built here because it is a
    scikit-learn model with a different interface.
    """
    if kind == "temporal":
        return TemporalTransformer(
            meta, model_cfg.d_model, model_cfg.n_heads, model_cfg.n_layers, model_cfg.dropout
        )
    if kind == "multimodal":
        return MultimodalCrossAttention(
            meta, model_cfg.d_model, model_cfg.n_heads, model_cfg.n_layers, model_cfg.dropout
        )
    raise ValueError(f"Unknown deep model kind: {kind} (expected 'temporal' or 'multimodal').")


# Map the class name stored in a checkpoint back to the factory key.
_CLASS_TO_KIND = {
    "TemporalTransformer": "temporal",
    "MultimodalCrossAttention": "multimodal",
}


class _ModelCfgView:
    """A tiny stand-in for ModelConfig built from a checkpoint's saved sizes."""

    def __init__(self, d: Dict):
        self.d_model = d["d_model"]
        self.n_heads = d["n_heads"]
        self.n_layers = d["n_layers"]
        self.dropout = d["dropout"]


def build_model_from_checkpoint(payload: Dict, meta: Dict) -> nn.Module:
    """Rebuild a deep model from a checkpoint payload and load its weights."""
    kind = _CLASS_TO_KIND.get(payload["kind"])
    if kind is None:
        raise ValueError(f"Checkpoint has an unknown model kind: {payload['kind']}.")
    model = build_model(kind, meta, _ModelCfgView(payload["model_cfg"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
