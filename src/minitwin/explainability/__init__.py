"""Explainability: feature importance, attention, occlusion, and patient summaries."""

from minitwin.explainability.attribution import (
    baseline_feature_importance,
    deep_attention_importance,
    occlusion_modality_importance,
    occlusion_visit_importance,
)
from minitwin.explainability.patient_summary import explain_patient

__all__ = [
    "baseline_feature_importance",
    "deep_attention_importance",
    "occlusion_modality_importance",
    "occlusion_visit_importance",
    "explain_patient",
]
