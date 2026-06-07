"""A small Streamlit viewer for a trained MiniTwinLab run.

Pick a synthetic patient, see their visit timeline and notes, and read the
model's prediction with its uncertainty and a short explanation. The interesting
part is the modality toggles in the sidebar: turn imaging or labs off and watch
the prediction (and the explanation) react, which is the whole point of a model
that handles missing modalities natively.

This is a Streamlit app, so it must be launched with the "streamlit run" command,
not with plain "python". First install the optional app extra, then run it. After
an experiment has produced outputs under outputs/:

    pip:  python -m pip install -e ".[app]"
          streamlit run src/minitwin/app/streamlit_app.py

    uv:   uv pip install -e ".[app]"
          uv run streamlit run src/minitwin/app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make the package importable when Streamlit runs this file directly.
_HERE = Path(__file__).resolve()
_SRC_ROOT = _HERE.parents[2]  # .../src
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# Streamlit is an optional dependency (the "app" extra). If it is missing, or if
# the file was launched with plain "python", explain the right command instead of
# dumping a raw import error.
try:
    import streamlit as st  # noqa: E402
except ModuleNotFoundError:
    print("Streamlit is not installed. It is an optional extra. Install it and then")
    print("launch this file with the 'streamlit run' command (not plain python):\n")
    print("  pip:  python -m pip install -e \".[app]\"")
    print("        streamlit run src/minitwin/app/streamlit_app.py\n")
    print("  uv:   uv pip install -e \".[app]\"")
    print("        uv run streamlit run src/minitwin/app/streamlit_app.py")
    sys.exit(1)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from minitwin.data.dataset import MiniTwinDataset, collate_patients  # noqa: E402
from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES, MODALITY_ORDER  # noqa: E402
from minitwin.explainability.attribution import occlusion_modality_importance  # noqa: E402
from minitwin.explainability.patient_summary import explain_patient  # noqa: E402
from minitwin.models import build_model_from_checkpoint  # noqa: E402
from minitwin.training.train import load_checkpoint  # noqa: E402

_REPO_ROOT = _HERE.parents[3]
_DEFAULT_OUTPUT = os.environ.get("MINITWIN_OUTPUT", str(_REPO_ROOT / "outputs"))


@st.cache_resource(show_spinner=False)
def load_run(output_dir: str):
    """Load meta, the test patients, and the multimodal model from an output dir."""
    out = Path(output_dir)
    meta_path = out / "data" / "meta.json"
    test_path = out / "data" / "test_trajectories.json"
    ckpt_path = out / "checkpoints" / "multimodal_cross_attention.pt"
    for p in (meta_path, test_path, ckpt_path):
        if not p.exists():
            return None, None, None, str(p)
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(test_path, "r", encoding="utf-8") as fh:
        test_patients = json.load(fh)
    payload = load_checkpoint(ckpt_path)
    model = build_model_from_checkpoint(payload, meta)
    return meta, test_patients, model, None


def apply_toggles(sample: dict, enabled: dict, noise: float, seed: int) -> dict:
    """Return a copy of a patient sample with some modalities off and optional noise."""
    s = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sample.items()}
    for name in MODALITY_ORDER:
        if not enabled.get(name, True):
            s[f"{name}_present"] = torch.zeros_like(s[f"{name}_present"])
            s[name] = torch.zeros_like(s[name])
    if noise > 0:
        g = torch.Generator().manual_seed(seed)
        for name in CONTINUOUS_MODALITIES:
            extra = torch.randn(s[name].shape, generator=g) * noise
            s[name] = s[name] + extra * s[f"{name}_present"].unsqueeze(-1)
    return s


def predicted_risk(model, batch, device) -> float:
    model.eval()
    with torch.no_grad():
        logit = model({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()})
    return float(torch.sigmoid(logit).item())


def main() -> None:
    st.set_page_config(page_title="MiniTwinLab", layout="wide")
    st.title("MiniTwinLab: synthetic patient twin viewer")
    st.caption("Synthetic data only. This is a research prototype, not for clinical use.")

    output_dir = st.sidebar.text_input("Output directory", _DEFAULT_OUTPUT)
    meta, test_patients, model, missing = load_run(output_dir)
    if missing is not None:
        st.warning(
            "Could not find a finished run. I was looking for:\n\n"
            f"`{missing}`\n\n"
            "Run an experiment first, for example:\n\n"
            "`python scripts/run_experiment.py --config configs/default.yaml`"
        )
        st.stop()

    device = torch.device("cpu")
    dataset = MiniTwinDataset(test_patients, meta)

    # Sidebar controls.
    idx = st.sidebar.number_input(
        "Patient (test index)", min_value=0, max_value=len(dataset) - 1, value=0, step=1
    )
    idx = int(idx)
    patient = test_patients[idx]

    st.sidebar.markdown("**Modalities to include**")
    enabled = {}
    for name in MODALITY_ORDER:
        enabled[name] = st.sidebar.checkbox(name, value=True)
    noise = st.sidebar.slider("Extra measurement noise (sigma)", 0.0, 1.5, 0.0, 0.1)

    sample = dataset[idx]
    modified = apply_toggles(sample, enabled, noise, seed=1234 + idx)
    batch = collate_patients([modified])

    risk = predicted_risk(model, batch, device)
    base_prob, modality_deltas = occlusion_modality_importance(model, batch, device)

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Visit timeline")
        visits = patient["visits"]
        times = [v["t_days"] for v in visits]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        for row, name in enumerate(MODALITY_ORDER):
            xs = [t for t, v in zip(times, visits) if v["present"][name] and enabled.get(name, True)]
            ax.scatter(xs, [row] * len(xs), s=60, color="#3b6ea5")
        ax.set_yticks(range(len(MODALITY_ORDER)))
        ax.set_yticklabels(MODALITY_ORDER)
        ax.set_xlabel("days since first visit")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Notes and presence by visit")
        table_rows = []
        for i, v in enumerate(visits):
            table_rows.append(
                {
                    "visit": i + 1,
                    "day": v["t_days"],
                    **{m: ("yes" if (v["present"][m] and enabled.get(m, True)) else "-") for m in MODALITY_ORDER},
                    "note": v["text"] if v["present"]["text"] and enabled.get("text", True) else "",
                }
            )
        st.dataframe(table_rows, use_container_width=True)

    with right:
        st.subheader("Prediction")
        st.metric("Predicted progression risk", f"{risk:.2f}")
        st.caption(f"True (synthetic) label for this patient: {patient['label']}")

        explanation = explain_patient(model, dataset, idx, meta, device, mc_samples=30)
        st.metric("Uncertainty (std over MC dropout)", f"{explanation['uncertainty_std']:.3f}")

        st.subheader("Modality importance (occlusion)")
        abs_imp = {k: abs(v) for k, v in modality_deltas.items()}
        total = sum(abs_imp.values()) or 1.0
        norm = {k: v / total for k, v in abs_imp.items()}
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.barh(list(norm.keys()), list(norm.values()), color="#3b6ea5")
        ax2.set_xlabel("relative influence on the prediction")
        st.pyplot(fig2)
        plt.close(fig2)

        st.subheader("Explanation")
        st.write(explanation["narrative"])


main()
