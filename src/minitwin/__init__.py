"""MiniTwinLab: a small synthetic benchmark for multimodal digital patient twins.

The package is split into a few pieces that mirror how I actually worked on it:

- ``minitwin.data`` makes the synthetic cohort and turns it into tensors.
- ``minitwin.models`` holds the three models (baseline, temporal transformer,
  multimodal cross-attention) plus the small building blocks they share.
- ``minitwin.training`` has the training loop, metrics, and the robustness checks.
- ``minitwin.explainability`` turns a single patient into a readable explanation.
- ``minitwin.app`` is the optional Streamlit viewer.

Everything runs on synthetic data only. See the README for the (important) caveats.
"""

__version__ = "0.1.0"
