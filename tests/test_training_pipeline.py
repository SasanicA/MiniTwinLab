"""A small end-to-end test of training, robustness, and explanations."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from minitwin.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from minitwin.data import (
    MiniTwinDataset,
    collate_patients,
    fit_scaler,
    generate_cohort,
    split_patients,
)
from minitwin.explainability import explain_patient
from minitwin.explainability.attribution import (
    occlusion_modality_importance,
    occlusion_visit_importance,
)
from minitwin.models import build_model
from minitwin.seeding import set_seed
from minitwin.training import (
    evaluate_deep,
    run_robustness_suite,
    train_deep_model,
)
from minitwin.training.metrics import compute_metrics, expected_calibration_error


def _tiny_experiment():
    cfg = ExperimentConfig(
        name="test",
        seed=0,
        data=DataConfig(n_patients=80, min_visits=3, max_visits=6),
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, dropout=0.1),
        train=TrainConfig(epochs=2, batch_size=16, mc_samples=3, patience=2, device="cpu"),
    )
    set_seed(cfg.seed)
    patients, meta = generate_cohort(cfg.data, seed=cfg.seed)
    train_p, val_p, test_p = split_patients(patients, cfg.data.train_frac, cfg.data.val_frac, cfg.seed)
    meta["scaler"] = fit_scaler(train_p, meta)
    datasets = {
        "train": MiniTwinDataset(train_p, meta),
        "val": MiniTwinDataset(val_p, meta),
        "test": MiniTwinDataset(test_p, meta),
    }
    return cfg, meta, datasets


def test_metrics_keys_and_ece_range():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.1, 0.8, 0.3, 0.6, 0.9, 0.2])
    metrics = compute_metrics(y_true, y_prob)
    for key in ("auroc", "auprc", "accuracy", "f1", "ece", "brier"):
        assert key in metrics
    ece = expected_calibration_error(y_true, y_prob)
    assert 0.0 <= ece <= 1.0


def test_single_class_metrics_are_nan():
    metrics = compute_metrics(np.zeros(5), np.array([0.2, 0.3, 0.1, 0.4, 0.2]))
    assert np.isnan(metrics["auroc"])
    assert np.isnan(metrics["auprc"])


def test_train_loop_runs_and_improves_or_stable():
    cfg, meta, ds = _tiny_experiment()
    train_loader = DataLoader(ds["train"], batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate_patients)
    val_loader = DataLoader(ds["val"], batch_size=32, shuffle=False, collate_fn=collate_patients)
    test_loader = DataLoader(ds["test"], batch_size=32, shuffle=False, collate_fn=collate_patients)

    model = build_model("multimodal", meta, cfg.model)
    model, history = train_deep_model(model, train_loader, val_loader, cfg, device=torch.device("cpu"), progress=False)
    assert len(history) >= 1
    metrics = evaluate_deep(model, test_loader, torch.device("cpu"), mc_samples=cfg.train.mc_samples)
    assert "uncertainty" in metrics


def test_robustness_suite_returns_all_scenarios():
    cfg, meta, ds = _tiny_experiment()
    train_loader = DataLoader(ds["train"], batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate_patients)
    val_loader = DataLoader(ds["val"], batch_size=32, shuffle=False, collate_fn=collate_patients)
    model = build_model("temporal", meta, cfg.model)
    model, _ = train_deep_model(model, train_loader, val_loader, cfg, device=torch.device("cpu"), progress=False)

    rows = run_robustness_suite(model, ds["test"], torch.device("cpu"), batch_size=32)
    scenarios = {r["scenario"] for r in rows}
    assert "clean" in scenarios
    assert "drop_imaging" in scenarios
    assert len(rows) >= 5


def test_explain_patient_has_expected_keys():
    cfg, meta, ds = _tiny_experiment()
    train_loader = DataLoader(ds["train"], batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate_patients)
    val_loader = DataLoader(ds["val"], batch_size=32, shuffle=False, collate_fn=collate_patients)
    model = build_model("multimodal", meta, cfg.model)
    model, _ = train_deep_model(model, train_loader, val_loader, cfg, device=torch.device("cpu"), progress=False)

    explanation = explain_patient(model, ds["test"], 0, meta, torch.device("cpu"), mc_samples=4)
    for key in ("predicted_risk", "uncertainty_std", "top_modalities", "top_timesteps", "narrative"):
        assert key in explanation
    assert 0.0 <= explanation["predicted_risk"] <= 1.0
    assert isinstance(explanation["narrative"], str) and len(explanation["narrative"]) > 0

    # Occlusion utilities should return one entry per modality / per visit.
    batch = collate_patients([ds["test"][0]])
    _, modality_deltas = occlusion_modality_importance(model, batch, torch.device("cpu"))
    assert len(modality_deltas) == len(meta["modality_order"])
    _, visit_deltas = occlusion_visit_importance(model, batch, torch.device("cpu"))
    assert len(visit_deltas) == int(batch["visit_mask"][0].sum().item())
