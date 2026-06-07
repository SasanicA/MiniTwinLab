"""A short, self-contained demo you can run in under a minute.

It generates a small cohort, trains the multimodal model briefly, evaluates it,
and prints a plain-language explanation for one patient. It is deliberately tiny
so you can see the whole shape of the project quickly. For real numbers, use
``scripts/run_experiment.py`` with ``configs/default.yaml``.

    python examples/demo.py
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from torch.utils.data import DataLoader  # noqa: E402

from minitwin.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig  # noqa: E402
from minitwin.data import (  # noqa: E402
    MiniTwinDataset,
    collate_patients,
    fit_scaler,
    generate_cohort,
    split_patients,
)
from minitwin.explainability import explain_patient  # noqa: E402
from minitwin.models import (  # noqa: E402
    BaselineModel,
    build_baseline_features,
    build_model,
)
from minitwin.seeding import set_seed  # noqa: E402
from minitwin.training import (  # noqa: E402
    build_ablation_table,
    evaluate_baseline,
    evaluate_deep,
    resolve_device,
    train_deep_model,
)


def main() -> None:
    cfg = ExperimentConfig(
        name="demo",
        seed=0,
        data=DataConfig(n_patients=300, min_visits=4, max_visits=9),
        model=ModelConfig(d_model=48, n_heads=4, n_layers=1, dropout=0.2),
        train=TrainConfig(epochs=6, batch_size=32, mc_samples=20, patience=4, device="cpu"),
    )
    set_seed(cfg.seed)
    device = resolve_device(cfg)

    print("Generating a small synthetic cohort ...")
    patients, meta = generate_cohort(cfg.data, seed=cfg.seed)
    train_p, val_p, test_p = split_patients(patients, cfg.data.train_frac, cfg.data.val_frac, cfg.seed)
    meta["scaler"] = fit_scaler(train_p, meta)

    train_ds = MiniTwinDataset(train_p, meta)
    val_ds = MiniTwinDataset(val_p, meta)
    test_ds = MiniTwinDataset(test_p, meta)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=collate_patients)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_patients)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate_patients)

    # Baseline.
    X_train, y_train, _ = build_baseline_features(train_p, meta)
    X_test, y_test, _ = build_baseline_features(test_p, meta)
    baseline = BaselineModel(seed=cfg.seed).fit(X_train, y_train)
    baseline_metrics = evaluate_baseline(baseline, X_test, y_test)

    # Multimodal model.
    print("Training the multimodal cross-attention model (briefly) ...")
    model = build_model("multimodal", meta, cfg.model)
    model, _ = train_deep_model(model, train_loader, val_loader, cfg, device=device, progress=False)
    model_metrics = evaluate_deep(model, test_loader, device, mc_samples=cfg.train.mc_samples)

    print("\nTest metrics:")
    table = build_ablation_table({"baseline": baseline_metrics, "multimodal_cross_attention": model_metrics})
    print(table.to_string(index=False))

    print("\nExplanation for one test patient:")
    explanation = explain_patient(model, test_ds, 0, meta, device, mc_samples=cfg.train.mc_samples)
    print(" ", explanation["narrative"])


if __name__ == "__main__":
    main()
