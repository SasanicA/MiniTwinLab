"""The training loop and the inference helpers that go with it.

The loop is intentionally plain: Adam, gradient clipping, early stopping on the
validation AUROC, and a CSV log of what happened each epoch. The more interesting
helpers are the two prediction functions. ``predict_proba_deep`` is the ordinary
single pass, and ``predict_with_uncertainty`` runs the model several times with
dropout left on (Monte Carlo dropout) to get both a prediction and a sense of how
unsure the model is.
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from minitwin.config import ExperimentConfig
from minitwin.models.utils import enable_dropout
from minitwin.training.losses import bce_loss, compute_pos_weight
from minitwin.training.metrics import compute_metrics


def resolve_device(cfg: ExperimentConfig) -> torch.device:
    """Pick the device. 'auto' uses CUDA when it is actually available."""
    want = cfg.train.device
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _collect_labels(loader: DataLoader) -> np.ndarray:
    labels: List[float] = []
    for batch in loader:
        labels.extend(batch["label"].tolist())
    return np.asarray(labels)


def predict_proba_deep(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """One forward pass over the loader. Returns (y_true, y_prob)."""
    model.eval()
    ys: List[float] = []
    ps: List[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            logits = model(batch)
            probs = torch.sigmoid(logits)
            ps.extend(probs.detach().cpu().tolist())
            ys.extend(batch["label"].detach().cpu().tolist())
    return np.asarray(ys), np.asarray(ps)


def predict_with_uncertainty(
    model: nn.Module, loader: DataLoader, device: torch.device, n_samples: int = 30
) -> Dict[str, np.ndarray]:
    """Monte Carlo dropout prediction.

    Runs the model ``n_samples`` times with dropout active and returns the mean
    probability, the predictive entropy of that mean, and the standard deviation
    across samples (a simple stand-in for how much the model wobbles).
    """
    model.eval()
    enable_dropout(model)  # flip only the dropout layers back to train mode

    all_probs: List[np.ndarray] = []
    y_true: Optional[np.ndarray] = None
    with torch.no_grad():
        for _ in range(n_samples):
            ps: List[float] = []
            ys: List[float] = []
            for batch in loader:
                batch = move_batch_to_device(batch, device)
                logits = model(batch)
                ps.extend(torch.sigmoid(logits).detach().cpu().tolist())
                ys.extend(batch["label"].detach().cpu().tolist())
            all_probs.append(np.asarray(ps))
            if y_true is None:
                y_true = np.asarray(ys)

    probs = np.stack(all_probs, axis=0)  # (n_samples, N)
    mean_prob = probs.mean(axis=0)
    std_prob = probs.std(axis=0)
    eps = 1e-8
    entropy = -(
        mean_prob * np.log(mean_prob + eps) + (1 - mean_prob) * np.log(1 - mean_prob + eps)
    )
    model.eval()  # put dropout back to eval for anything that follows
    return {
        "y_true": y_true,
        "mean_prob": mean_prob,
        "std": std_prob,
        "entropy": entropy,
    }


def _write_history(history: List[Dict[str, float]], path: Optional[Path]) -> None:
    if path is None or not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(history[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def train_deep_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
    device: Optional[torch.device] = None,
    log_path: Optional[Path] = None,
    ckpt_path: Optional[Path] = None,
    progress: bool = True,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Train a deep model with early stopping on validation AUROC.

    Returns the model with its best weights loaded and the per-epoch history.
    """
    device = device or resolve_device(cfg)
    model = model.to(device)

    pos_weight = compute_pos_weight(_collect_labels(train_loader))
    criterion = bce_loss(pos_weight, device=str(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    best_score = -np.inf
    best_state = copy.deepcopy(model.state_dict())
    patience_left = cfg.train.patience
    history: List[Dict[str, float]] = []

    epoch_iter = range(1, cfg.train.epochs + 1)
    for epoch in epoch_iter:
        model.train()
        running = 0.0
        n_batches = 0
        batch_iter = train_loader
        if progress:
            batch_iter = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.train.epochs}", leave=False)
        for batch in batch_iter:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch["label"])
            loss.backward()
            if cfg.train.grad_clip and cfg.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            running += float(loss.item())
            n_batches += 1

        train_loss = running / max(n_batches, 1)
        y_true, y_prob = predict_proba_deep(model, val_loader, device)
        val_metrics = compute_metrics(y_true, y_prob)

        # AUROC is the selection metric, but fall back to F1 if it is undefined
        # (which only happens on a degenerate validation split).
        score = val_metrics["auroc"]
        if np.isnan(score):
            score = val_metrics["f1"]

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_auroc": round(val_metrics["auroc"], 5),
            "val_auprc": round(val_metrics["auprc"], 5),
            "val_f1": round(val_metrics["f1"], 5),
            "val_ece": round(val_metrics["ece"], 5),
        }
        history.append(row)
        if progress:
            tqdm.write(
                f"epoch {epoch:3d} | train loss {train_loss:.4f} | "
                f"val AUROC {val_metrics['auroc']:.4f} | val F1 {val_metrics['f1']:.4f}"
            )

        if score > best_score + 1e-5:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            patience_left = cfg.train.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                if progress:
                    tqdm.write(f"early stopping at epoch {epoch} (best score {best_score:.4f})")
                break

    model.load_state_dict(best_state)
    _write_history(history, log_path)
    if ckpt_path is not None:
        save_checkpoint(model, ckpt_path, kind=type(model).__name__, model_cfg=cfg.model)
    return model, history


def pretrain_multimodal(
    model: nn.Module,
    train_loader: DataLoader,
    cfg: ExperimentConfig,
    device: Optional[torch.device] = None,
    progress: bool = True,
) -> nn.Module:
    """Self-supervised masked-token pretraining for the multimodal model.

    This trains :meth:`MultimodalCrossAttention.forward_pretrain` for a few epochs
    so the encoder learns the structure of the data before it ever sees a label.
    The same model instance is then handed to ``train_deep_model`` for fine-tuning.
    """
    if not hasattr(model, "forward_pretrain"):
        raise ValueError("This model does not support pretraining.")
    device = device or resolve_device(cfg)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)

    for epoch in range(1, cfg.train.pretrain_epochs + 1):
        model.train()
        running = 0.0
        n_batches = 0
        batch_iter = train_loader
        if progress:
            batch_iter = tqdm(train_loader, desc=f"pretrain {epoch}/{cfg.train.pretrain_epochs}", leave=False)
        for batch in batch_iter:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()
            loss = model.forward_pretrain(batch, cfg.train.pretrain_mask_ratio, generator=generator)
            loss.backward()
            if cfg.train.grad_clip and cfg.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            running += float(loss.item())
            n_batches += 1
        if progress:
            tqdm.write(f"pretrain epoch {epoch:3d} | recon loss {running / max(n_batches, 1):.4f}")
    return model


def save_checkpoint(model: nn.Module, path: Path, kind: str, model_cfg) -> None:
    """Save weights plus enough config to rebuild the model later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "kind": kind,
        "model_cfg": {
            "d_model": model_cfg.d_model,
            "n_heads": model_cfg.n_heads,
            "n_layers": model_cfg.n_layers,
            "dropout": model_cfg.dropout,
        },
    }
    torch.save(payload, path)


def load_checkpoint(path: Path) -> dict:
    """Load a checkpoint payload saved by :func:`save_checkpoint`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)
