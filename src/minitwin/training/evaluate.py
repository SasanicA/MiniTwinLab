"""Evaluation helpers that tie the metrics to the models.

These take a trained model and a loader (or a baseline and a feature matrix) and
return a tidy metrics dict. ``build_ablation_table`` then stacks the three models
into one table, which is the headline comparison in the README.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from minitwin.models.baseline import BaselineModel
from minitwin.training.metrics import compute_metrics
from minitwin.training.train import predict_proba_deep, predict_with_uncertainty


def evaluate_deep(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mc_samples: int = 0,
) -> Dict[str, float]:
    """Evaluate a deep model.

    If ``mc_samples`` is greater than zero we use Monte Carlo dropout, which also
    gives us a mean predictive entropy to report as ``uncertainty``.
    """
    if mc_samples and mc_samples > 0:
        out = predict_with_uncertainty(model, loader, device, n_samples=mc_samples)
        metrics = compute_metrics(out["y_true"], out["mean_prob"])
        metrics["uncertainty"] = float(np.mean(out["entropy"]))
    else:
        y_true, y_prob = predict_proba_deep(model, loader, device)
        metrics = compute_metrics(y_true, y_prob)
    return metrics


def evaluate_baseline(model: BaselineModel, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Evaluate the classical baseline on a feature matrix."""
    y_prob = model.predict_proba(X)
    return compute_metrics(y, y_prob)


def build_ablation_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Turn {model_name: metrics} into a sorted table.

    Sorted by AUROC descending so the strongest model is on top.
    """
    rows = []
    for name, metrics in results.items():
        row = {"model": name}
        row.update({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    if "auroc" in df.columns:
        df = df.sort_values("auroc", ascending=False, na_position="last").reset_index(drop=True)
    return df
