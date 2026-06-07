"""Metrics for a binary clinical prediction.

Nothing exotic here, but I wanted calibration in the mix, not just ranking
metrics. A model can have a great AUROC and still be badly overconfident, which
matters a lot in a clinical setting, so expected calibration error and the Brier
score sit right next to AUROC and AUPRC.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def expected_calibration_error(
    y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10
) -> float:
    """Expected calibration error with equal-width probability bins.

    For each bin we compare the average predicted probability (confidence) with the
    fraction of positives (accuracy), and average the gap weighted by how many
    samples land in the bin.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return float("nan")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            in_bin = (y_prob >= lo) & (y_prob <= hi)
        else:
            in_bin = (y_prob >= lo) & (y_prob < hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        confidence = float(y_prob[in_bin].mean())
        accuracy = float(y_true[in_bin].mean())
        ece += (count / n) * abs(accuracy - confidence)
    return float(ece)


def compute_metrics(
    y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5
) -> Dict[str, float]:
    """Bundle the standard metrics into one dict.

    AUROC and AUPRC are undefined when only one class is present, so they come back
    as NaN in that case instead of raising.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    metrics: Dict[str, float] = {}
    if len(np.unique(y_true)) < 2:
        metrics["auroc"] = float("nan")
        metrics["auprc"] = float("nan")
    else:
        metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
        metrics["auprc"] = float(average_precision_score(y_true, y_prob))
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    metrics["ece"] = expected_calibration_error(y_true, y_prob)
    metrics["brier"] = float(brier_score_loss(y_true, y_prob))
    return metrics
