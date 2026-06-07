"""Splitting the cohort and fitting the feature scaler.

Two small but important jobs live here. First, splitting patients into train,
validation, and test sets in a reproducible way. Second, fitting normalization
statistics on the training set only, which is the honest way to do it. The scaler
is then applied to all three splits but never gets to peek at validation or test.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES


def split_patients(
    patients: List[Dict[str, Any]],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Shuffle and split patients into (train, val, test).

    The split is by patient, not by visit, so a single patient never has some
    visits in train and others in test.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(patients))
    n_train = int(round(train_frac * len(patients)))
    n_val = int(round(val_frac * len(patients)))
    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val :]

    train = [patients[i] for i in train_idx]
    val = [patients[i] for i in val_idx]
    test = [patients[i] for i in test_idx]
    return train, val, test


def fit_scaler(train_patients: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Dict[str, list]]:
    """Compute per-modality mean and std using only observed values from the train set.

    Missing readings are skipped (a missing lab is not a zero, it is just absent).
    The standard deviation is floored at a small value so we never divide by zero
    for a modality that happened to be constant.
    """
    scaler: Dict[str, Dict[str, list]] = {}
    for name in CONTINUOUS_MODALITIES:
        collected: List[List[float]] = []
        for p in train_patients:
            for visit in p["visits"]:
                if visit["present"][name]:
                    collected.append(visit[name])
        if collected:
            arr = np.asarray(collected, dtype=np.float64)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
        else:
            dim = meta["modalities"][name]["dim"]
            mean = np.zeros(dim)
            std = np.ones(dim)
        std = np.maximum(std, 1e-6)
        scaler[name] = {"mean": mean.tolist(), "std": std.tolist()}
    return scaler
