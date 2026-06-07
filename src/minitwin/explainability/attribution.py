"""Ways to ask a model what it paid attention to.

There are three flavours here, on purpose. The baseline gets classical feature
importance. The deep models expose their attention, which is cheap but only ever a
hint. And both deep models get occlusion, which is the one I trust most: hide a
modality or a visit, see how much the prediction moves, and that change is the
attribution. Occlusion is model agnostic and answers the question a clinician
would actually ask ("what happens to the prediction if we did not have the scan").
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES, MODALITY_ORDER
from minitwin.training.train import move_batch_to_device


def baseline_feature_importance(
    importances: np.ndarray, feature_names: List[str], top_k: int = 15
) -> List[Tuple[str, float]]:
    """Return the top_k (name, importance) pairs, largest first."""
    order = np.argsort(importances)[::-1][:top_k]
    return [(feature_names[i], float(importances[i])) for i in order]


def _predicted_prob(model: nn.Module, batch: Dict[str, torch.Tensor], device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        logit = model(move_batch_to_device(batch, device))
    return float(torch.sigmoid(logit).item())


def deep_attention_importance(
    model: nn.Module, batch: Dict[str, torch.Tensor], device: torch.device
) -> Dict[str, Any]:
    """Pull the attention-based importances out of a deep model.

    The multimodal model returns both modality and visit importance. The temporal
    transformer only has a per-visit attention pool, so modality importance comes
    back empty for it (use occlusion in that case).
    """
    model.eval()
    with torch.no_grad():
        _, info = model(move_batch_to_device(batch, device), return_attention=True)

    result: Dict[str, Any] = {}
    if "modality_importance" in info:
        mod = info["modality_importance"][0].cpu().numpy()
        total = mod.sum()
        if total > 0:
            mod = mod / total
        result["modality_importance"] = {MODALITY_ORDER[i]: float(mod[i]) for i in range(len(MODALITY_ORDER))}
    if "visit_importance" in info:
        vis = info["visit_importance"][0].cpu().numpy()
        result["visit_importance"] = vis.tolist()
    return result


def occlusion_modality_importance(
    model: nn.Module, batch: Dict[str, torch.Tensor], device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """How much does removing each modality change the predicted risk?

    Positive means the modality was pushing the risk up. Works for any model that
    reads the standard batch dict.
    """
    base_prob = _predicted_prob(model, batch, device)
    deltas: Dict[str, float] = {}
    for name in MODALITY_ORDER:
        modified = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        modified[f"{name}_present"] = torch.zeros_like(modified[f"{name}_present"])
        modified[name] = torch.zeros_like(modified[name])
        deltas[name] = base_prob - _predicted_prob(model, modified, device)
    return base_prob, deltas


def occlusion_visit_importance(
    model: nn.Module, batch: Dict[str, torch.Tensor], device: torch.device
) -> Tuple[float, List[float]]:
    """How much does removing each visit change the predicted risk?

    Each real visit is masked out in turn (treated as padding and all modalities
    blanked) and we record the change in predicted probability.
    """
    base_prob = _predicted_prob(model, batch, device)
    visit_mask = batch["visit_mask"]
    T = int(visit_mask[0].sum().item())
    deltas: List[float] = []
    for t in range(T):
        modified = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        modified["visit_mask"][0, t] = 0.0
        for name in MODALITY_ORDER:
            modified[f"{name}_present"][0, t] = 0.0
        deltas.append(base_prob - _predicted_prob(model, modified, device))
    return base_prob, deltas
