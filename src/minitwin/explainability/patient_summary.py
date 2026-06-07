"""Turn one patient into a readable explanation.

This is the function I would actually demo. Given a patient, it returns the
predicted risk, how confident the model is, which modalities and visits mattered
most, and a short narrative that says all of that in plain English. The narrative
is deliberately honest about what it is describing: a model running on a synthetic
patient, not a real person.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from minitwin.data.dataset import collate_patients
from minitwin.data.synthetic_generator import MODALITY_ORDER
from minitwin.explainability.attribution import (
    occlusion_modality_importance,
    occlusion_visit_importance,
)
from minitwin.models.utils import enable_dropout
from minitwin.training.train import move_batch_to_device

_DAYS_PER_YEAR = 365.0


def _mc_uncertainty(model: nn.Module, batch: Dict[str, torch.Tensor], device: torch.device, n_samples: int):
    """Monte Carlo dropout on a single patient. Returns (mean_prob, std, entropy)."""
    model.eval()
    enable_dropout(model)
    probs: List[float] = []
    with torch.no_grad():
        for _ in range(n_samples):
            logit = model(move_batch_to_device(batch, device))
            probs.append(float(torch.sigmoid(logit).item()))
    model.eval()
    probs = np.asarray(probs)
    mean = float(probs.mean())
    std = float(probs.std())
    eps = 1e-8
    entropy = float(-(mean * np.log(mean + eps) + (1 - mean) * np.log(1 - mean + eps)))
    return mean, std, entropy


def explain_patient(
    model: nn.Module,
    dataset: Dataset,
    index: int,
    meta: Dict[str, Any],
    device: torch.device,
    mc_samples: int = 30,
) -> Dict[str, Any]:
    """Build a full explanation dictionary for one patient in ``dataset``."""
    if index < 0 or index >= len(dataset):
        raise IndexError(f"Patient index {index} out of range (dataset has {len(dataset)}).")

    sample = dataset[index]
    batch = collate_patients([sample])

    mean_prob, std, entropy = _mc_uncertainty(model, batch, device, mc_samples)

    base_prob, modality_deltas = occlusion_modality_importance(model, batch, device)
    _, visit_deltas = occlusion_visit_importance(model, batch, device)

    # Which modalities were ever observed for this patient.
    observed = [name for name in MODALITY_ORDER if float(sample[f"{name}_present"].sum()) > 0]

    n_visits = int(sample["length"])
    times_days = (sample["times"].cpu().numpy() * _DAYS_PER_YEAR)
    time_span_days = float(times_days.max() - times_days.min()) if n_visits > 1 else 0.0

    # Rank modalities and visits by how much they move the prediction (absolute).
    top_modalities = sorted(modality_deltas.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_modalities = [(name, round(delta, 4)) for name, delta in top_modalities if name in observed][:3]

    visit_rank = np.argsort(np.abs(visit_deltas))[::-1][:3]
    top_timesteps = [{"visit": int(t) + 1, "delta": round(float(visit_deltas[t]), 4)} for t in visit_rank]

    narrative = _build_narrative(
        n_visits=n_visits,
        time_span_days=time_span_days,
        observed=observed,
        risk=mean_prob,
        std=std,
        top_modalities=top_modalities,
        top_timesteps=top_timesteps,
    )

    return {
        "patient_id": int(sample["patient_id"]),
        "predicted_risk": round(mean_prob, 4),
        "uncertainty_std": round(std, 4),
        "uncertainty_entropy": round(entropy, 4),
        "n_visits": n_visits,
        "time_span_days": round(time_span_days, 1),
        "observed_modalities": observed,
        "top_modalities": top_modalities,
        "top_timesteps": top_timesteps,
        "narrative": narrative,
    }


def _confidence_phrase(std: float) -> str:
    if std < 0.05:
        return "fairly confident"
    if std < 0.12:
        return "moderately confident"
    return "not very confident"


def _build_narrative(
    n_visits: int,
    time_span_days: float,
    observed: List[str],
    risk: float,
    std: float,
    top_modalities: List,
    top_timesteps: List[Dict[str, Any]],
) -> str:
    """Compose the plain-language summary."""
    parts: List[str] = []
    parts.append(
        f"This patient has {n_visits} visits spanning about {time_span_days:.0f} days."
    )
    if observed:
        parts.append("The modalities recorded for this patient were " + ", ".join(observed) + ".")

    risk_word = "high" if risk >= 0.66 else ("moderate" if risk >= 0.33 else "low")
    parts.append(
        f"The model predicts a progression risk of {risk:.2f} ({risk_word}), and it is "
        f"{_confidence_phrase(std)} (standard deviation {std:.2f} across Monte Carlo dropout samples)."
    )

    if top_modalities:
        driver = top_modalities[0][0]
        parts.append(
            f"By occlusion, the modality that moves the prediction the most is {driver}"
            + (f", followed by {top_modalities[1][0]}." if len(top_modalities) > 1 else ".")
        )

    if top_timesteps:
        visit_nums = ", ".join(f"visit {d['visit']}" for d in top_timesteps[:2])
        parts.append(f"The most influential visits are {visit_nums}.")

    parts.append(
        "This is a synthetic patient, so the explanation describes the model and the toy "
        "generator, not a real person."
    )
    return " ".join(parts)
