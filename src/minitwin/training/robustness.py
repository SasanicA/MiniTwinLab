"""Robustness checks under realistic degradations.

A model that looks great on clean test data can still fall apart the moment a
modality goes missing or the inputs get noisy, which is exactly what happens in
the real world. This module re-runs evaluation on deliberately damaged versions of
the test set so we can see how gracefully each model degrades.

The damage is applied through a thin dataset wrapper so the underlying tensors are
never mutated, and it is seeded per sample so the results are reproducible.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

from minitwin.data.dataset import collate_patients
from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES, MODALITY_ORDER
from minitwin.training.metrics import compute_metrics
from minitwin.training.train import predict_proba_deep


def _clone_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sample.items()}


def _apply_perturbation(sample: Dict[str, Any], spec: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Apply one perturbation spec to a single (already cloned) sample."""
    s = _clone_sample(sample)

    if "drop_modality" in spec:
        name = spec["drop_modality"]
        s[f"{name}_present"] = torch.zeros_like(s[f"{name}_present"])
        s[name] = torch.zeros_like(s[name])

    if "extra_missing" in spec:
        p = float(spec["extra_missing"])
        g = torch.Generator().manual_seed(seed)
        for name in MODALITY_ORDER:
            present = s[f"{name}_present"]
            keep = (torch.rand(present.shape, generator=g) >= p).float()
            s[f"{name}_present"] = present * keep
            if name == "genomics":
                s[name] = s[name] * s[f"{name}_present"].unsqueeze(-1).long()
            else:
                s[name] = s[name] * s[f"{name}_present"].unsqueeze(-1)

    if "noise" in spec:
        sigma = float(spec["noise"])
        g = torch.Generator().manual_seed(seed + 1)
        for name in CONTINUOUS_MODALITIES:
            noise = torch.randn(s[name].shape, generator=g) * sigma
            s[name] = s[name] + noise * s[f"{name}_present"].unsqueeze(-1)

    if "truncate" in spec:
        k = max(1, int(spec["truncate"]))
        T = s["length"]
        k = min(k, T)
        s["length"] = k
        s["times"] = s["times"][:k]
        for name in CONTINUOUS_MODALITIES:
            s[name] = s[name][:k]
            s[f"{name}_present"] = s[f"{name}_present"][:k]
        s["genomics"] = s["genomics"][:k]
        s["genomics_present"] = s["genomics_present"][:k]
        s["text"] = s["text"][:k]
        s["text_present"] = s["text_present"][:k]

    return s


class PerturbedDataset(Dataset):
    """Wrap a dataset and apply a perturbation spec on the fly."""

    def __init__(self, base: Dataset, spec: Dict[str, Any], base_seed: int = 12345):
        self.base = base
        self.spec = spec
        self.base_seed = base_seed

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return _apply_perturbation(self.base[idx], self.spec, self.base_seed + idx)


# The scenarios reported in the README. "clean" is the reference point.
DEFAULT_SCENARIOS: List[tuple] = [
    ("clean", {}),
    ("drop_imaging", {"drop_modality": "imaging"}),
    ("drop_labs", {"drop_modality": "labs"}),
    ("drop_text", {"drop_modality": "text"}),
    ("extra_missing_0.3", {"extra_missing": 0.3}),
    ("noise_0.5", {"noise": 0.5}),
    ("truncate_4", {"truncate": 4}),
]


def run_robustness_suite(
    model,
    base_dataset: Dataset,
    device: torch.device,
    batch_size: int = 64,
    scenarios: List[tuple] = None,
) -> "List[Dict[str, Any]]":
    """Evaluate the model under each scenario and return a list of metric rows."""
    scenarios = scenarios or DEFAULT_SCENARIOS
    rows: List[Dict[str, Any]] = []
    for name, spec in scenarios:
        dataset = PerturbedDataset(base_dataset, spec) if spec else base_dataset
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_patients)
        y_true, y_prob = predict_proba_deep(model, loader, device)
        metrics = compute_metrics(y_true, y_prob)
        row = {"scenario": name}
        row.update({k: round(v, 4) for k, v in metrics.items()})
        rows.append(row)
    return rows
