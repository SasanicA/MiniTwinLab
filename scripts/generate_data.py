"""Generate and save the synthetic cohort without training anything.

Useful when you just want the data to poke at:

    python scripts/generate_data.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

import numpy as np  # noqa: E402

from minitwin.config import load_config  # noqa: E402
from minitwin.data import fit_scaler, generate_cohort, save_cohort, split_patients  # noqa: E402
from minitwin.seeding import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the MiniTwinLab synthetic cohort.")
    parser.add_argument("--config", default=os.path.join(_REPO_ROOT, "configs", "default.yaml"))
    parser.add_argument("--output", default=None, help="Override output_dir from the config.")
    parser.add_argument("--seed", type=int, default=None, help="Override the seed from the config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output:
        cfg.output_dir = args.output
    if args.seed is not None:
        cfg.seed = args.seed

    set_seed(cfg.seed)
    cfg.make_dirs()

    patients, meta = generate_cohort(cfg.data, seed=cfg.seed)
    train_p, _, test_p = split_patients(patients, cfg.data.train_frac, cfg.data.val_frac, cfg.seed)
    meta["scaler"] = fit_scaler(train_p, meta)
    save_cohort(patients, meta, cfg.data_dir)
    with open(cfg.data_dir / "test_trajectories.json", "w", encoding="utf-8") as fh:
        json.dump(test_p, fh)

    prevalence = float(np.mean([p["label"] for p in patients]))
    print(f"Wrote {len(patients)} patients to {cfg.data_dir}")
    print(f"Label prevalence: {prevalence:.3f}")
    print("Files: trajectories.json, meta.json, visits.csv, arrays.npz, test_trajectories.json")


if __name__ == "__main__":
    main()
