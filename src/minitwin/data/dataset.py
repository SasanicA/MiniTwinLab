"""Turn patient dicts into padded tensors a model can consume.

Each patient becomes a small bundle of per-visit tensors. Because patients have
different numbers of visits, the collate function pads every batch to the longest
trajectory in it and hands back a ``visit_mask`` so the models know which visit
slots are real.

For every modality we keep two things: the values, and a ``*_present`` mask that
says whether the modality was actually measured at that visit. Missing continuous
values are stored as zeros after normalization, but the mask is what the models
rely on, not the zeros.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES, MODALITY_ORDER

# Days are converted to years so the time values sit in a friendly numeric range
# for the time embedding.
_DAYS_PER_YEAR = 365.0


class MiniTwinDataset(Dataset):
    """Wraps a list of patients and precomputes their tensors.

    Args:
        patients: the split (train, val, or test) to wrap.
        meta: the cohort metadata. Must already contain a fitted ``scaler``.
    """

    def __init__(self, patients: List[Dict[str, Any]], meta: Dict[str, Any]):
        if meta.get("scaler") is None:
            raise ValueError(
                "meta['scaler'] is missing. Call fit_scaler on the training split "
                "and attach it to meta before building datasets."
            )
        self.meta = meta
        self.vocab_size = meta["modalities"]["text"]["vocab_size"]
        self.genomics_fields = meta["modalities"]["genomics"]["n_fields"]
        self._scaler = {
            name: {
                "mean": np.asarray(meta["scaler"][name]["mean"], dtype=np.float32),
                "std": np.asarray(meta["scaler"][name]["std"], dtype=np.float32),
            }
            for name in CONTINUOUS_MODALITIES
        }
        self.samples = [self._encode_patient(p) for p in patients]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]

    def _encode_patient(self, p: Dict[str, Any]) -> Dict[str, Any]:
        visits = p["visits"]
        T = len(visits)

        times = np.array([v["t_days"] for v in visits], dtype=np.float32) / _DAYS_PER_YEAR

        sample: Dict[str, Any] = {
            "patient_id": int(p["patient_id"]),
            "label": float(p["label"]),
            "length": T,
            "times": torch.from_numpy(times),
        }

        # Continuous modalities, normalized with the train-set scaler.
        for name in CONTINUOUS_MODALITIES:
            dim = self.meta["modalities"][name]["dim"]
            feats = np.zeros((T, dim), dtype=np.float32)
            present = np.zeros(T, dtype=np.float32)
            mean = self._scaler[name]["mean"]
            std = self._scaler[name]["std"]
            for i, v in enumerate(visits):
                if v["present"][name]:
                    feats[i] = (np.asarray(v[name], dtype=np.float32) - mean) / std
                    present[i] = 1.0
            sample[name] = torch.from_numpy(feats)
            sample[f"{name}_present"] = torch.from_numpy(present)

        # Genomics: integer fields, zeros where not measured.
        gen = np.zeros((T, self.genomics_fields), dtype=np.int64)
        gen_present = np.zeros(T, dtype=np.float32)
        for i, v in enumerate(visits):
            if v["present"]["genomics"]:
                gen[i] = np.asarray(v["genomics"], dtype=np.int64)
                gen_present[i] = 1.0
        sample["genomics"] = torch.from_numpy(gen)
        sample["genomics_present"] = torch.from_numpy(gen_present)

        # Text: bag-of-words counts, zeros where no note.
        text = np.zeros((T, self.vocab_size), dtype=np.float32)
        text_present = np.zeros(T, dtype=np.float32)
        for i, v in enumerate(visits):
            if v["present"]["text"]:
                text[i] = np.asarray(v["text_counts"], dtype=np.float32)
                text_present[i] = 1.0
        sample["text"] = torch.from_numpy(text)
        sample["text_present"] = torch.from_numpy(text_present)

        return sample


def collate_patients(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Pad a list of patient samples into a single batch.

    Returns a dict of tensors. Sequence tensors have shape (B, T_max, ...), the
    ``*_present`` masks are (B, T_max), and ``visit_mask`` is (B, T_max) with 1 for
    a real visit and 0 for padding.
    """
    B = len(batch)
    lengths = [b["length"] for b in batch]
    T = max(lengths)

    meta_names_continuous = CONTINUOUS_MODALITIES
    out: Dict[str, torch.Tensor] = {}

    out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    out["patient_id"] = torch.tensor([b["patient_id"] for b in batch], dtype=torch.long)
    out["length"] = torch.tensor(lengths, dtype=torch.long)

    visit_mask = torch.zeros(B, T, dtype=torch.float32)
    times = torch.zeros(B, T, dtype=torch.float32)
    for i, b in enumerate(batch):
        Ti = b["length"]
        visit_mask[i, :Ti] = 1.0
        times[i, :Ti] = b["times"]
    out["visit_mask"] = visit_mask
    out["times"] = times

    # Continuous modalities.
    for name in meta_names_continuous:
        dim = batch[0][name].shape[-1]
        feats = torch.zeros(B, T, dim, dtype=torch.float32)
        present = torch.zeros(B, T, dtype=torch.float32)
        for i, b in enumerate(batch):
            Ti = b["length"]
            feats[i, :Ti] = b[name]
            present[i, :Ti] = b[f"{name}_present"]
        out[name] = feats
        out[f"{name}_present"] = present

    # Genomics.
    n_fields = batch[0]["genomics"].shape[-1]
    gen = torch.zeros(B, T, n_fields, dtype=torch.long)
    gen_present = torch.zeros(B, T, dtype=torch.float32)
    for i, b in enumerate(batch):
        Ti = b["length"]
        gen[i, :Ti] = b["genomics"]
        gen_present[i, :Ti] = b["genomics_present"]
    out["genomics"] = gen
    out["genomics_present"] = gen_present

    # Text.
    vocab = batch[0]["text"].shape[-1]
    text = torch.zeros(B, T, vocab, dtype=torch.float32)
    text_present = torch.zeros(B, T, dtype=torch.float32)
    for i, b in enumerate(batch):
        Ti = b["length"]
        text[i, :Ti] = b["text"]
        text_present[i, :Ti] = b["text_present"]
    out["text"] = text
    out["text_present"] = text_present

    return out
