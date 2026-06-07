"""Tests for the models: forward shapes, attention, uncertainty, pretraining."""

import numpy as np
import torch

from minitwin.config import DataConfig, ModelConfig
from minitwin.data import (
    MiniTwinDataset,
    collate_patients,
    fit_scaler,
    generate_cohort,
    split_patients,
)
from minitwin.models import (
    BaselineModel,
    build_baseline_features,
    build_model,
    count_parameters,
)
from minitwin.training.train import predict_with_uncertainty
from torch.utils.data import DataLoader


def _setup(seed=0):
    cfg = DataConfig(n_patients=48, min_visits=3, max_visits=6)
    patients, meta = generate_cohort(cfg, seed=seed)
    train_p, _, _ = split_patients(patients, 0.7, 0.15, seed=seed)
    meta["scaler"] = fit_scaler(train_p, meta)
    dataset = MiniTwinDataset(train_p, meta)
    batch = collate_patients([dataset[i] for i in range(8)])
    return meta, dataset, batch


def _model_cfg():
    return ModelConfig(d_model=32, n_heads=2, n_layers=1, dropout=0.1)


def test_temporal_forward_shape():
    meta, _, batch = _setup()
    model = build_model("temporal", meta, _model_cfg())
    logits = model(batch)
    assert logits.shape == (batch["label"].shape[0],)
    assert torch.isfinite(logits).all()


def test_multimodal_forward_and_attention():
    meta, _, batch = _setup()
    model = build_model("multimodal", meta, _model_cfg())
    logits, info = model(batch, return_attention=True)
    assert logits.shape == (batch["label"].shape[0],)
    assert torch.isfinite(logits).all()
    # Attention-derived importances should have the right shapes.
    assert info["modality_importance"].shape[1] == len(meta["modality_order"])
    assert info["visit_importance"].shape == batch["visit_mask"].shape


def test_multimodal_pretrain_loss_is_scalar():
    meta, _, batch = _setup()
    model = build_model("multimodal", meta, _model_cfg())
    loss = model.forward_pretrain(batch, mask_ratio=0.5)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()  # gradients should flow


def test_mc_dropout_returns_uncertainty():
    meta, dataset, _ = _setup()
    model = build_model("multimodal", meta, _model_cfg())
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_patients)
    out = predict_with_uncertainty(model, loader, torch.device("cpu"), n_samples=4)
    n = len(dataset)
    assert out["mean_prob"].shape == (n,)
    assert out["std"].shape == (n,)
    assert np.all(out["mean_prob"] >= 0) and np.all(out["mean_prob"] <= 1)


def test_baseline_fit_predict():
    meta, _, _ = _setup()
    cfg = DataConfig(n_patients=48, min_visits=3, max_visits=6)
    patients, meta2 = generate_cohort(cfg, seed=1)
    X, y, names = build_baseline_features(patients, meta2)
    assert X.shape[0] == len(patients)
    assert len(names) == X.shape[1]
    model = BaselineModel(seed=0).fit(X, y)
    probs = model.predict_proba(X)
    assert probs.shape == (len(patients),)
    assert np.all((probs >= 0) & (probs <= 1))
    imp = model.feature_importance()
    assert imp.shape[0] == X.shape[1]


def test_parameter_counts_are_positive():
    meta, _, _ = _setup()
    for kind in ("temporal", "multimodal"):
        model = build_model(kind, meta, _model_cfg())
        assert count_parameters(model) > 0
