"""Training, evaluation, metrics, and robustness checks."""

from minitwin.training.metrics import compute_metrics, expected_calibration_error
from minitwin.training.train import (
    pretrain_multimodal,
    predict_proba_deep,
    predict_with_uncertainty,
    resolve_device,
    train_deep_model,
    save_checkpoint,
    load_checkpoint,
)
from minitwin.training.evaluate import (
    build_ablation_table,
    evaluate_baseline,
    evaluate_deep,
)
from minitwin.training.robustness import PerturbedDataset, run_robustness_suite

__all__ = [
    "compute_metrics",
    "expected_calibration_error",
    "pretrain_multimodal",
    "predict_proba_deep",
    "predict_with_uncertainty",
    "resolve_device",
    "train_deep_model",
    "save_checkpoint",
    "load_checkpoint",
    "build_ablation_table",
    "evaluate_baseline",
    "evaluate_deep",
    "PerturbedDataset",
    "run_robustness_suite",
]
