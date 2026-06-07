"""Configuration for a full experiment, kept as plain dataclasses.

I like configs that are typed and have sensible defaults, so the YAML file only
needs to list the things you actually want to change. Anything missing from the
YAML falls back to the default defined here. Unknown keys are ignored rather than
crashing, which makes it easy to keep a few extra notes in the config file.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass
class DataConfig:
    """Everything about the synthetic cohort generator."""

    n_patients: int = 1200
    train_frac: float = 0.70
    val_frac: float = 0.15  # the rest becomes the test set
    min_visits: int = 4
    max_visits: int = 12

    # Modality sizes. These are the "widths" of each modality vector.
    labs_dim: int = 8
    pathology_dim: int = 5
    imaging_dim: int = 16
    genomics_fields: int = 6
    genomics_cardinality: int = 3  # each genomics field is a value in {0, 1, 2}

    # Mix of patient archetypes: progressor, responder, stable. Must sum to 1.
    archetype_probs: List[float] = field(default_factory=lambda: [0.40, 0.30, 0.30])

    # How noisy each continuous modality is. Imaging is the cleanest signal on
    # purpose, so a model that uses imaging well should come out ahead. The noise
    # is high enough that any single visit is only a rough snapshot, which is what
    # pushes the work onto reading the trajectory rather than one reading.
    noise_imaging: float = 0.6
    noise_labs: float = 0.9
    noise_pathology: float = 0.8

    # How often each modality is actually measured at a visit. Imaging is ordered
    # more often when the patient looks sicker, which makes the missingness itself
    # informative (this is the "conditionally informative missingness" bit).
    present_labs: float = 0.90
    present_pathology: float = 0.55
    present_imaging_base: float = 0.40
    present_imaging_severity: float = 0.45
    present_text: float = 0.80
    present_genomics_followup: float = 0.10  # genomics is almost always only at visit 1

    # Time between visits in days. Sicker patients are seen more often, so the
    # gaps between visits also carry information.
    dt_base_days: float = 60.0
    dt_severity_days: float = 40.0
    dt_shape: float = 2.0  # gamma shape for the interval noise

    # Latent disease dynamics (per day).
    rate_progressor: float = 0.004
    rate_responder: float = -0.003
    rate_stable: float = 0.0005
    severity_noise: float = 0.05

    # How the binary label is built from the trajectory. The dominant term is the
    # peak severity (the worst point reached), which a model has to find somewhere
    # in the sequence. A bag-of-features baseline that only sees the mean and the
    # last value cannot reconstruct that peak, so this is what gives the temporal
    # models room to win. The trend near the end and the final level add to it, and
    # the genomics risk variant nudges it as a static prior.
    label_bias: float = -0.30
    label_peak_weight: float = 3.5
    label_final_weight: float = 1.0
    label_slope_weight: float = 2.5  # rewards a rising trajectory near the end
    genomics_risk_weight: float = 0.6

    # A separate seed used only for the fixed projection matrices that map the
    # latent state to each modality. Keeping this fixed means the "physics" of the
    # cohort stays the same even if you change the cohort seed.
    generator_seed: int = 7


@dataclass
class ModelConfig:
    """Shared sizes for the two deep models."""

    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.2


@dataclass
class TrainConfig:
    """Training, evaluation, and uncertainty settings."""

    epochs: int = 25
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6  # early stopping on validation AUROC
    grad_clip: float = 1.0
    mc_samples: int = 30  # Monte Carlo dropout passes at evaluation time
    baseline_model: str = "random_forest"  # or "logistic_regression"
    device: str = "auto"  # "auto", "cpu", or "cuda"
    num_workers: int = 0

    # Optional self-supervised pretraining for the multimodal model.
    pretrain: bool = False
    pretrain_epochs: int = 10
    pretrain_mask_ratio: float = 0.5


@dataclass
class ExperimentConfig:
    """The whole thing: a name, a seed, where outputs go, and the three sub-configs."""

    name: str = "minitwin_default"
    seed: int = 42
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # Convenience paths, all derived from output_dir.
    @property
    def data_dir(self) -> Path:
        return Path(self.output_dir) / "data"

    @property
    def ckpt_dir(self) -> Path:
        return Path(self.output_dir) / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return Path(self.output_dir) / "metrics"

    @property
    def figures_dir(self) -> Path:
        return Path(self.output_dir) / "figures"

    @property
    def logs_dir(self) -> Path:
        return Path(self.output_dir) / "logs"

    def make_dirs(self) -> None:
        for p in (self.data_dir, self.ckpt_dir, self.metrics_dir, self.figures_dir, self.logs_dir):
            p.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _from_dict(cls, data: Dict[str, Any]):
    """Build a dataclass from a dict, ignoring unknown keys and filling defaults.

    This is deliberately forgiving. If the YAML has a typo or an extra key it gets
    skipped instead of raising, and anything not mentioned keeps its default.
    """
    if data is None:
        data = {}
    if not is_dataclass(cls):
        return data
    known = {f.name: f for f in fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in known:
            continue
        f = known[key]
        # Recurse into nested dataclasses (the three sub-configs).
        if is_dataclass(f.type) and isinstance(value, dict):
            kwargs[key] = _from_dict(f.type, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a YAML file into an ExperimentConfig.

    Raises a clear error if the file is missing or is not valid YAML, since a
    silent failure here would waste a lot of debugging time later.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ValueError(f"Could not parse YAML config {path}: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level.")

    cfg = ExperimentConfig(
        name=raw.get("name", "minitwin_default"),
        seed=int(raw.get("seed", 42)),
        output_dir=raw.get("output_dir", "outputs"),
        data=_from_dict(DataConfig, raw.get("data", {})),
        model=_from_dict(ModelConfig, raw.get("model", {})),
        train=_from_dict(TrainConfig, raw.get("train", {})),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: ExperimentConfig) -> None:
    """Catch the config mistakes that would otherwise blow up deep in the code."""
    if not 0 < cfg.data.train_frac < 1:
        raise ValueError("data.train_frac must be between 0 and 1.")
    if not 0 <= cfg.data.val_frac < 1:
        raise ValueError("data.val_frac must be between 0 and 1.")
    if cfg.data.train_frac + cfg.data.val_frac >= 1:
        raise ValueError("train_frac + val_frac must leave room for a test set.")
    if cfg.data.min_visits < 2:
        raise ValueError("Patients need at least 2 visits for a sequence model to be meaningful.")
    if cfg.data.max_visits < cfg.data.min_visits:
        raise ValueError("data.max_visits must be >= data.min_visits.")
    if cfg.model.d_model % cfg.model.n_heads != 0:
        raise ValueError("model.d_model must be divisible by model.n_heads.")
    if abs(sum(cfg.data.archetype_probs) - 1.0) > 1e-6:
        raise ValueError("data.archetype_probs must sum to 1.")
    if cfg.train.baseline_model not in {"random_forest", "logistic_regression"}:
        raise ValueError("train.baseline_model must be 'random_forest' or 'logistic_regression'.")
