"""Train a single model on data that was already generated.

This is handy when you want to iterate on one model without rerunning the full
pipeline. It expects the cohort to exist already (run generate_data.py first).

    python scripts/train_model.py --config configs/default.yaml --model multimodal
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

import joblib  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from minitwin.config import load_config  # noqa: E402
from minitwin.data import (  # noqa: E402
    MiniTwinDataset,
    collate_patients,
    fit_scaler,
    load_cohort,
    split_patients,
)
from minitwin.models import BaselineModel, build_baseline_features, build_model, count_parameters  # noqa: E402
from minitwin.seeding import set_seed  # noqa: E402
from minitwin.training import (  # noqa: E402
    evaluate_baseline,
    evaluate_deep,
    pretrain_multimodal,
    resolve_device,
    train_deep_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one MiniTwinLab model.")
    parser.add_argument("--config", default=os.path.join(_REPO_ROOT, "configs", "default.yaml"))
    parser.add_argument("--model", required=True, choices=["baseline", "temporal", "multimodal"])
    parser.add_argument("--pretrain", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    cfg.make_dirs()
    device = resolve_device(cfg)

    patients, meta = load_cohort(cfg.data_dir)
    train_p, val_p, test_p = split_patients(patients, cfg.data.train_frac, cfg.data.val_frac, cfg.seed)
    if meta.get("scaler") is None:
        meta["scaler"] = fit_scaler(train_p, meta)

    if args.model == "baseline":
        X_train, y_train, names = build_baseline_features(train_p, meta)
        X_test, y_test, _ = build_baseline_features(test_p, meta)
        model = BaselineModel(kind=cfg.train.baseline_model, seed=cfg.seed).fit(X_train, y_train)
        metrics = evaluate_baseline(model, X_test, y_test)
        joblib.dump({"model": model, "feature_names": names}, cfg.ckpt_dir / "baseline.joblib")
        print("baseline test metrics:", metrics)
        return

    train_ds = MiniTwinDataset(train_p, meta)
    val_ds = MiniTwinDataset(val_p, meta)
    test_ds = MiniTwinDataset(test_p, meta)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate_patients)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate_patients)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, collate_fn=collate_patients)

    model = build_model(args.model, meta, cfg.model)
    print(f"{args.model}: {count_parameters(model):,} parameters")
    if args.model == "multimodal" and (args.pretrain or cfg.train.pretrain):
        model = pretrain_multimodal(model, train_loader, cfg, device=device)

    ckpt_path = cfg.ckpt_dir / (f"{args.model}.pt" if args.model == "temporal" else "multimodal_cross_attention.pt")
    if args.model == "temporal":
        ckpt_path = cfg.ckpt_dir / "temporal_transformer.pt"
    model, _ = train_deep_model(
        model, train_loader, val_loader, cfg, device=device,
        log_path=cfg.logs_dir / f"{args.model}.csv", ckpt_path=ckpt_path,
    )
    metrics = evaluate_deep(model, test_loader, device, mc_samples=cfg.train.mc_samples)
    print(f"{args.model} test metrics:", metrics)


if __name__ == "__main__":
    main()
