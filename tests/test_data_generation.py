"""Tests for the synthetic cohort generator and the dataset."""

import numpy as np
import torch

from minitwin.config import DataConfig
from minitwin.data import (
    MiniTwinDataset,
    collate_patients,
    fit_scaler,
    generate_cohort,
    load_cohort,
    save_cohort,
    split_patients,
)
from minitwin.data.synthetic_generator import MODALITY_ORDER


def _small_cfg():
    return DataConfig(n_patients=40, min_visits=3, max_visits=6)


def test_generation_is_deterministic():
    cfg = _small_cfg()
    a, _ = generate_cohort(cfg, seed=123)
    b, _ = generate_cohort(cfg, seed=123)
    labels_a = [p["label"] for p in a]
    labels_b = [p["label"] for p in b]
    assert labels_a == labels_b
    # And a different seed should give different data.
    c, _ = generate_cohort(cfg, seed=124)
    assert [p["label"] for p in c] != labels_a


def test_labels_are_binary_and_visits_nonempty():
    patients, meta = generate_cohort(_small_cfg(), seed=1)
    for p in patients:
        assert p["label"] in (0, 1)
        assert len(p["visits"]) >= 3
        for visit in p["visits"]:
            # No visit may be completely empty.
            assert any(visit["present"][m] for m in MODALITY_ORDER)
    assert "text_vocab" in meta and len(meta["text_vocab"]) > 0


def test_genomics_is_present_at_first_visit():
    patients, _ = generate_cohort(_small_cfg(), seed=2)
    for p in patients:
        assert p["visits"][0]["present"]["genomics"] is True


def test_save_and_load_roundtrip(tmp_path):
    patients, meta = generate_cohort(_small_cfg(), seed=3)
    save_cohort(patients, meta, tmp_path)
    loaded_patients, loaded_meta = load_cohort(tmp_path)
    assert len(loaded_patients) == len(patients)
    assert loaded_meta["modality_order"] == meta["modality_order"]
    assert (tmp_path / "visits.csv").exists()
    assert (tmp_path / "arrays.npz").exists()


def test_dataset_shapes_and_collate():
    patients, meta = generate_cohort(_small_cfg(), seed=4)
    train_p, _, _ = split_patients(patients, 0.7, 0.15, seed=4)
    meta["scaler"] = fit_scaler(train_p, meta)
    dataset = MiniTwinDataset(train_p, meta)

    sample = dataset[0]
    assert sample["labs"].shape[-1] == meta["modalities"]["labs"]["dim"]
    assert sample["genomics"].dtype == torch.long

    batch = collate_patients([dataset[i] for i in range(min(5, len(dataset)))])
    B = min(5, len(dataset))
    assert batch["labs"].dim() == 3 and batch["labs"].shape[0] == B
    assert batch["visit_mask"].shape == batch["times"].shape
    # Padding must be consistent: where visit_mask is 0, presence must be 0.
    pad = batch["visit_mask"] == 0
    assert torch.all(batch["labs_present"][pad] == 0)


def test_scaler_fits_only_on_train():
    patients, meta = generate_cohort(_small_cfg(), seed=5)
    train_p, _, _ = split_patients(patients, 0.7, 0.15, seed=5)
    scaler = fit_scaler(train_p, meta)
    for name in ("labs", "pathology", "imaging"):
        assert len(scaler[name]["mean"]) == meta["modalities"][name]["dim"]
        assert np.all(np.asarray(scaler[name]["std"]) > 0)
