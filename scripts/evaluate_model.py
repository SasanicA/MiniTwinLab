"""Evaluate a saved deep-model checkpoint on the test split.

    python scripts/evaluate_model.py --config configs/default.yaml \
        --checkpoint outputs/checkpoints/multimodal_cross_attention.pt
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from torch.utils.data import DataLoader  # noqa: E402

from minitwin.config import load_config  # noqa: E402
from minitwin.data import MiniTwinDataset, collate_patients, fit_scaler, load_cohort, split_patients  # noqa: E402
from minitwin.models import build_model_from_checkpoint  # noqa: E402
from minitwin.training import evaluate_deep, load_checkpoint, resolve_device, run_robustness_suite  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a MiniTwinLab checkpoint.")
    parser.add_argument("--config", default=os.path.join(_REPO_ROOT, "configs", "default.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--robustness", action="store_true", help="Also run the robustness suite.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg)

    patients, meta = load_cohort(cfg.data_dir)
    train_p, _, test_p = split_patients(patients, cfg.data.train_frac, cfg.data.val_frac, cfg.seed)
    if meta.get("scaler") is None:
        meta["scaler"] = fit_scaler(train_p, meta)

    payload = load_checkpoint(args.checkpoint)
    model = build_model_from_checkpoint(payload, meta)

    test_ds = MiniTwinDataset(test_p, meta)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, collate_fn=collate_patients)

    metrics = evaluate_deep(model, test_loader, device, mc_samples=cfg.train.mc_samples)
    print("test metrics:", metrics)

    if args.robustness:
        print("robustness:")
        for row in run_robustness_suite(model, test_ds, device, batch_size=128):
            print(" ", row)


if __name__ == "__main__":
    main()
