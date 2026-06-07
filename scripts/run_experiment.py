"""Run the whole thing end to end with one command.

This generates the cohort, trains all three models, evaluates them, runs the
robustness suite, writes an example patient explanation, saves a few figures, and
prints a summary table. Everything lands under the output directory from the
config so the Streamlit app can pick it up afterwards.

    python scripts/run_experiment.py --config configs/default.yaml
    python scripts/run_experiment.py --config configs/smoke.yaml --pretrain
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Make the package importable when running the script directly (no install needed).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from minitwin.config import load_config  # noqa: E402
from minitwin.data import (  # noqa: E402
    MiniTwinDataset,
    collate_patients,
    fit_scaler,
    generate_cohort,
    save_cohort,
    split_patients,
)
from minitwin.explainability import explain_patient  # noqa: E402
from minitwin.models import (  # noqa: E402
    BaselineModel,
    build_baseline_features,
    build_model,
    count_parameters,
)
from minitwin.seeding import set_seed  # noqa: E402
from minitwin.training import (  # noqa: E402
    build_ablation_table,
    evaluate_baseline,
    evaluate_deep,
    pretrain_multimodal,
    resolve_device,
    run_robustness_suite,
    train_deep_model,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the MiniTwinLab experiment end to end.")
    p.add_argument("--config", default=os.path.join(_REPO_ROOT, "configs", "default.yaml"))
    p.add_argument("--output", default=None, help="Override output_dir from the config.")
    p.add_argument("--seed", type=int, default=None, help="Override the seed from the config.")
    p.add_argument("--pretrain", action="store_true", help="Self-supervised pretraining for the multimodal model.")
    p.add_argument("--no-progress", action="store_true", help="Hide the per-batch progress bars.")
    return p.parse_args()


def save_bar(values: dict, title: str, ylabel: str, path, ylim=None) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(values.keys())
    heights = [values[n] for n in names]
    ax.bar(names, heights, color="#3b6ea5")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    for i, h in enumerate(heights):
        ax.text(i, h, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_patient_timeline(patient: dict, path) -> None:
    """Draw one patient's visits as lanes per modality over time."""
    from minitwin.data.synthetic_generator import MODALITY_ORDER

    visits = patient["visits"]
    times = [v["t_days"] for v in visits]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for row, name in enumerate(MODALITY_ORDER):
        xs = [t for t, v in zip(times, visits) if v["present"][name]]
        ys = [row] * len(xs)
        ax.scatter(xs, ys, s=60, color="#3b6ea5")
    ax.set_yticks(range(len(MODALITY_ORDER)))
    ax.set_yticklabels(MODALITY_ORDER)
    ax.set_xlabel("days since first visit")
    ax.set_title(f"patient {patient['patient_id']} (label={patient['label']}): modality presence over time")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.output:
        cfg.output_dir = args.output
    if args.seed is not None:
        cfg.seed = args.seed
    if args.pretrain:
        cfg.train.pretrain = True

    progress = not args.no_progress
    set_seed(cfg.seed)
    cfg.make_dirs()
    device = resolve_device(cfg)
    print(f"[minitwin] running '{cfg.name}' on {device}, outputs in {cfg.output_dir}")

    # 1. Data.
    print("[minitwin] generating synthetic cohort ...")
    patients, meta = generate_cohort(cfg.data, seed=cfg.seed)
    train_p, val_p, test_p = split_patients(patients, cfg.data.train_frac, cfg.data.val_frac, cfg.seed)
    meta["scaler"] = fit_scaler(train_p, meta)
    save_cohort(patients, meta, cfg.data_dir)
    with open(cfg.data_dir / "test_trajectories.json", "w", encoding="utf-8") as fh:
        json.dump(test_p, fh)
    with open(cfg.metrics_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
    prevalence = float(np.mean([p["label"] for p in patients]))
    print(f"[minitwin] {len(patients)} patients | split {len(train_p)}/{len(val_p)}/{len(test_p)} | label prevalence {prevalence:.3f}")

    train_ds = MiniTwinDataset(train_p, meta)
    val_ds = MiniTwinDataset(val_p, meta)
    test_ds = MiniTwinDataset(test_p, meta)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate_patients)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate_patients)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, collate_fn=collate_patients)

    results = {}

    # 2. Baseline.
    print("[minitwin] building baseline features ...")
    X_train, y_train, feature_names = build_baseline_features(train_p, meta)
    X_test, y_test, _ = build_baseline_features(test_p, meta)
    print(f"[minitwin] fitting random forest on {X_train.shape[0]} patients x {X_train.shape[1]} features ...")
    baseline = BaselineModel(kind=cfg.train.baseline_model, seed=cfg.seed).fit(X_train, y_train)
    results["baseline"] = evaluate_baseline(baseline, X_test, y_test)
    joblib.dump(
        {"model": baseline, "feature_names": feature_names},
        cfg.ckpt_dir / "baseline.joblib",
    )

    # 3. Temporal transformer.
    print("[minitwin] training temporal transformer ...")
    temporal = build_model("temporal", meta, cfg.model)
    print(f"           ({count_parameters(temporal):,} parameters)")
    temporal, _ = train_deep_model(
        temporal, train_loader, val_loader, cfg, device=device,
        log_path=cfg.logs_dir / "temporal_transformer.csv",
        ckpt_path=cfg.ckpt_dir / "temporal_transformer.pt",
        progress=progress,
    )
    results["temporal_transformer"] = evaluate_deep(temporal, test_loader, device, mc_samples=cfg.train.mc_samples)

    # 4. Multimodal cross-attention (optionally pretrained).
    multimodal = build_model("multimodal", meta, cfg.model)
    print(f"[minitwin] training multimodal cross-attention ({count_parameters(multimodal):,} parameters) ...")
    if cfg.train.pretrain:
        print("[minitwin] self-supervised pretraining (masked tokens) ...")
        multimodal = pretrain_multimodal(multimodal, train_loader, cfg, device=device, progress=progress)
    multimodal, _ = train_deep_model(
        multimodal, train_loader, val_loader, cfg, device=device,
        log_path=cfg.logs_dir / "multimodal_cross_attention.csv",
        ckpt_path=cfg.ckpt_dir / "multimodal_cross_attention.pt",
        progress=progress,
    )
    results["multimodal_cross_attention"] = evaluate_deep(multimodal, test_loader, device, mc_samples=cfg.train.mc_samples)

    # 5. Ablation table.
    table = build_ablation_table(results)
    table.to_csv(cfg.metrics_dir / "results.csv", index=False)
    with open(cfg.metrics_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    # 6. Robustness for both deep models.
    print("[minitwin] running robustness suite ...")
    rob_mm = run_robustness_suite(multimodal, test_ds, device, batch_size=128)
    rob_tt = run_robustness_suite(temporal, test_ds, device, batch_size=128)
    pd.DataFrame(rob_mm).to_csv(cfg.metrics_dir / "robustness_multimodal.csv", index=False)
    pd.DataFrame(rob_tt).to_csv(cfg.metrics_dir / "robustness_temporal.csv", index=False)

    # 7. One example patient explanation.
    example = explain_patient(multimodal, test_ds, 0, meta, device, mc_samples=max(cfg.train.mc_samples, 20))
    with open(cfg.metrics_dir / "example_patient.json", "w", encoding="utf-8") as fh:
        json.dump(example, fh, indent=2)

    # 8. Figures.
    auroc_by_model = {r["model"]: r["auroc"] for _, r in table.iterrows()}
    save_bar(auroc_by_model, "Test AUROC by model", "AUROC", cfg.figures_dir / "ablation_auroc.png", ylim=(0.5, 1.0))
    rob_auroc = {row["scenario"]: row["auroc"] for row in rob_mm}
    save_bar(rob_auroc, "Multimodal AUROC under perturbations", "AUROC", cfg.figures_dir / "robustness_multimodal.png", ylim=(0.5, 1.0))
    save_patient_timeline(test_p[0], cfg.figures_dir / "patient_timeline.png")

    # 9. Summary.
    print("\n================ RESULTS ================")
    print(table.to_string(index=False))
    print("\nExample patient explanation:")
    print(" ", example["narrative"])
    print(f"\nArtifacts written under: {cfg.output_dir}")
    print("  metrics/results.csv, metrics/robustness_*.csv, figures/*.png, checkpoints/*")
    print("To launch the viewer, install the app extra and use the 'streamlit run' command:")
    print("  pip:  python -m pip install -e \".[app]\"  then  streamlit run src/minitwin/app/streamlit_app.py")
    print("  uv:   uv pip install -e \".[app]\"  then  uv run streamlit run src/minitwin/app/streamlit_app.py")


if __name__ == "__main__":
    main()
