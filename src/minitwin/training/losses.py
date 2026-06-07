"""Loss helpers.

The label is binary and usually a bit imbalanced (more non-progressors than
progressors), so the loss can carry a positive-class weight to keep the model from
just predicting the majority class.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn


def compute_pos_weight(labels: Sequence[int]) -> Optional[float]:
    """Ratio of negatives to positives, used to up-weight the positive class.

    Returns None when there are no positives (in which case weighting is undefined
    and we just fall back to an unweighted loss).
    """
    labels = np.asarray(labels)
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    if n_pos == 0:
        return None
    return n_neg / n_pos


def bce_loss(pos_weight: Optional[float] = None, device: str = "cpu") -> nn.Module:
    """Binary cross-entropy on logits, optionally class weighted."""
    weight = torch.tensor([pos_weight], device=device) if pos_weight is not None else None
    return nn.BCEWithLogitsLoss(pos_weight=weight)
