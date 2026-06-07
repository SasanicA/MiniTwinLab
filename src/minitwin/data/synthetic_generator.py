"""Generate a synthetic cohort of multimodal patient trajectories.

The idea is to build a benchmark where the task is genuinely hard, but the ground
truth is fully known because we made it up. Every patient has a hidden disease
"severity" that drifts over time. All the modalities are noisy readings of that
hidden state, and the label depends on where the trajectory ends up (and how fast
it is moving at the end). That last part matters: it means a model that only looks
at averages will lose to a model that understands the order of events.

A few design choices worth calling out:

- Visits happen at irregular times. Sicker patients are seen more often, so even
  the gaps between visits carry a signal.
- Modalities go missing. Some of that is just random, but imaging is ordered more
  often when the patient looks sick, so the pattern of what is missing is itself
  informative.
- Genomics is (mostly) measured once and stays constant, like a real genotype. It
  acts as a static risk prior.
- Clinical notes are short templated phrases tied to the current severity, with a
  fair amount of noise so the text is not a giveaway.

None of this is real. It is a toy generator meant to exercise the modelling, not
to imitate any particular disease.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from minitwin.config import DataConfig

# The order matters: models turn modalities into tokens using these indices, so it
# has to stay fixed across data generation, training, and the app.
MODALITY_ORDER: List[str] = ["labs", "pathology", "imaging", "genomics", "text"]
CONTINUOUS_MODALITIES: List[str] = ["labs", "pathology", "imaging"]

# Short note templates grouped by what is going on. The model only ever sees a bag
# of words, so the exact wording does not matter much, but writing them out makes
# the synthetic notes readable when you inspect a patient by hand.
_NOTE_TEMPLATES: Dict[str, List[str]] = {
    "stable": [
        "stable disease no new findings",
        "tumor unchanged stable on imaging",
        "no evidence of progression overall",
    ],
    "response": [
        "partial response tumor reduced in size",
        "good response to therapy improving",
        "decrease in lesion burden favorable",
    ],
    "mild": [
        "mild progression new small lesion",
        "slight increase in tumor size",
        "minor interval growth noted",
    ],
    "severe": [
        "significant progression multiple new lesions",
        "marked disease progression worsening",
        "rapid growth widespread spread",
    ],
    "generic": [
        "routine follow up visit",
        "patient stable overall doing well",
        "review of recent results pending",
    ],
}


def _build_vocabulary() -> List[str]:
    """Collect every unique word across the note templates, sorted for stability."""
    words = set()
    for group in _NOTE_TEMPLATES.values():
        for phrase in group:
            words.update(phrase.split())
    return sorted(words)


def _severity_to_note_group(severity: float, archetype: str, rng: np.random.Generator) -> str:
    """Pick which kind of note to write for the current severity.

    70 percent of the time the note matches the severity bucket. The rest of the
    time it is either a generic filler line or a slightly wrong description, which
    is what keeps the text from trivially leaking the label.
    """
    roll = rng.random()
    if roll < 0.30:
        # Noise: either generic, or a neighbour bucket.
        if rng.random() < 0.6:
            return "generic"
        choices = ["stable", "response", "mild", "severe"]
        return rng.choice(choices)
    if archetype == "responder" and severity < 0.45 and rng.random() < 0.5:
        return "response"
    if severity < 0.35:
        return "stable"
    if severity < 0.6:
        return "mild"
    return "severe"


def _note_to_counts(note: str, vocab_index: Dict[str, int], vocab_size: int) -> np.ndarray:
    """Turn a note string into a bag-of-words count vector over the fixed vocab."""
    counts = np.zeros(vocab_size, dtype=np.float32)
    for word in note.split():
        idx = vocab_index.get(word)
        if idx is not None:
            counts[idx] += 1.0
    return counts


def _sample_archetype(probs: List[float], rng: np.random.Generator) -> str:
    names = ["progressor", "responder", "stable"]
    return rng.choice(names, p=probs)


def _make_projection_matrices(cfg: DataConfig) -> Dict[str, np.ndarray]:
    """Fixed maps from the latent state to each continuous modality.

    These use a separate seed (cfg.generator_seed) so the "physics" of the cohort
    stays constant even if you regenerate with a different cohort seed. The latent
    state is expanded to [severity, severity^2, 1] so the mapping is nonlinear,
    which gives the models something more interesting than a straight line to fit.
    """
    g = np.random.default_rng(cfg.generator_seed)
    return {
        "labs": g.normal(0.0, 1.0, size=(cfg.labs_dim, 3)),
        "pathology": g.normal(0.0, 1.0, size=(cfg.pathology_dim, 3)),
        "imaging": g.normal(0.0, 1.0, size=(cfg.imaging_dim, 3)),
    }


def _rate_for(archetype: str, cfg: DataConfig) -> float:
    if archetype == "progressor":
        return cfg.rate_progressor
    if archetype == "responder":
        return cfg.rate_responder
    return cfg.rate_stable


def generate_cohort(cfg: DataConfig, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate the full cohort.

    Args:
        cfg: the data configuration.
        seed: the cohort seed. Same seed plus same config gives the exact same data.

    Returns:
        patients: a list of patient dicts (see the module docstring for the shape).
        meta: a dictionary describing the modalities, the text vocabulary, and the
            config used. This travels with the data so the dataset and the app can
            rebuild everything without guessing.
    """
    rng = np.random.default_rng(seed)
    proj = _make_projection_matrices(cfg)
    vocab = _build_vocabulary()
    vocab_index = {w: i for i, w in enumerate(vocab)}
    vocab_size = len(vocab)

    patients: List[Dict[str, Any]] = []

    for pid in range(cfg.n_patients):
        archetype = _sample_archetype(cfg.archetype_probs, rng)
        rate = _rate_for(archetype, cfg)

        # Genotype is drawn once and held constant. Field 0 is a "risk variant"
        # that is more likely to be present in progressors, so genomics gives a
        # static head start on the label.
        genotype = rng.integers(0, cfg.genomics_cardinality, size=cfg.genomics_fields)
        if archetype == "progressor":
            genotype[0] = 2 if rng.random() < 0.7 else genotype[0]
        risk_flag = 1.0 if genotype[0] == 2 else 0.0

        n_visits = int(rng.integers(cfg.min_visits, cfg.max_visits + 1))

        # Starting severity depends a little on archetype.
        if archetype == "progressor":
            severity = rng.uniform(0.20, 0.50)
        else:
            severity = rng.uniform(0.10, 0.40)

        t_days = 0.0
        severities: List[float] = []
        visits: List[Dict[str, Any]] = []

        for v in range(n_visits):
            if v > 0:
                # Interval before this visit. Sicker -> shorter gap on average.
                mean_dt = max(10.0, cfg.dt_base_days - cfg.dt_severity_days * severity)
                scale = mean_dt / cfg.dt_shape
                dt = float(rng.gamma(cfg.dt_shape, scale))
                dt = max(3.0, dt)
                # Move the latent state forward in continuous time.
                severity = severity + rate * dt + rng.normal(0.0, cfg.severity_noise)
                severity = float(np.clip(severity, 0.0, 1.0))
                t_days += dt
            severities.append(severity)

            phi = np.array([severity, severity ** 2, 1.0], dtype=np.float64)
            present: Dict[str, bool] = {}
            visit: Dict[str, Any] = {"t_days": round(t_days, 2)}

            # Continuous modalities: noisy linear-in-phi readings of severity.
            for name, noise in (
                ("labs", cfg.noise_labs),
                ("pathology", cfg.noise_pathology),
                ("imaging", cfg.noise_imaging),
            ):
                value = proj[name] @ phi + rng.normal(0.0, noise, size=proj[name].shape[0])
                visit[name] = value.astype(np.float32).tolist()

            # Genomics value is constant; it is just a question of whether it was
            # measured at this visit.
            visit["genomics"] = genotype.astype(int).tolist()

            # Note text for this visit.
            group = _severity_to_note_group(severity, archetype, rng)
            note = rng.choice(_NOTE_TEMPLATES[group])
            visit["text"] = str(note)
            visit["text_counts"] = _note_to_counts(note, vocab_index, vocab_size).tolist()

            # Now decide what is actually observed.
            present["labs"] = rng.random() < cfg.present_labs
            present["pathology"] = rng.random() < cfg.present_pathology
            p_img = min(0.95, cfg.present_imaging_base + cfg.present_imaging_severity * severity)
            present["imaging"] = rng.random() < p_img
            present["text"] = rng.random() < cfg.present_text
            # Genomics: always at the first visit, rarely afterwards.
            present["genomics"] = True if v == 0 else (rng.random() < cfg.present_genomics_followup)

            # Never let a visit be completely empty; fall back to labs.
            if not any(present.values()):
                present["labs"] = True

            visit["present"] = {k: bool(present[k]) for k in MODALITY_ORDER}
            visits.append(visit)

        severities_arr = np.array(severities, dtype=np.float64)
        final_severity = float(severities_arr[-1])
        peak_severity = float(severities_arr.max())
        # Recent slope over the last few visits rewards a rising trajectory.
        k = min(3, len(severities_arr) - 1)
        recent_slope = float(severities_arr[-1] - severities_arr[-1 - k]) if k > 0 else 0.0

        logit = (
            cfg.label_bias
            + cfg.label_peak_weight * (peak_severity - 0.6)
            + cfg.label_final_weight * (final_severity - 0.5)
            + cfg.label_slope_weight * recent_slope
            + cfg.genomics_risk_weight * risk_flag
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        label = int(rng.random() < prob)

        patients.append(
            {
                "patient_id": pid,
                "archetype": archetype,
                "label": label,
                "label_prob": round(float(prob), 4),
                "final_severity": round(final_severity, 4),
                "peak_severity": round(peak_severity, 4),
                "severity_trajectory": [round(s, 4) for s in severities],
                "visits": visits,
            }
        )

    meta = {
        "modalities": {
            "labs": {"type": "continuous", "dim": cfg.labs_dim},
            "pathology": {"type": "continuous", "dim": cfg.pathology_dim},
            "imaging": {"type": "continuous", "dim": cfg.imaging_dim},
            "genomics": {
                "type": "categorical",
                "n_fields": cfg.genomics_fields,
                "cardinality": cfg.genomics_cardinality,
            },
            "text": {"type": "text", "vocab_size": vocab_size},
        },
        "modality_order": MODALITY_ORDER,
        "text_vocab": vocab,
        "n_patients": cfg.n_patients,
        "seed": seed,
        "scaler": None,  # filled in later by fit_scaler on the training split
    }
    return patients, meta


def save_cohort(
    patients: List[Dict[str, Any]],
    meta: Dict[str, Any],
    out_dir: str | Path,
    save_npz: bool = True,
) -> None:
    """Write the cohort to disk in a few formats.

    - ``trajectories.json`` and ``meta.json`` are the source of truth.
    - ``visits.csv`` is a flat, one-row-per-visit table that is handy for quick
      inspection in pandas or a spreadsheet.
    - ``arrays.npz`` (optional) stores the label and a couple of summary arrays.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "trajectories.json", "w", encoding="utf-8") as fh:
        json.dump(patients, fh)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    _write_visits_csv(patients, out_dir / "visits.csv")

    if save_npz:
        labels = np.array([p["label"] for p in patients], dtype=np.int64)
        final_sev = np.array([p["final_severity"] for p in patients], dtype=np.float32)
        n_visits = np.array([len(p["visits"]) for p in patients], dtype=np.int64)
        np.savez_compressed(
            out_dir / "arrays.npz",
            patient_id=np.array([p["patient_id"] for p in patients]),
            label=labels,
            final_severity=final_sev,
            n_visits=n_visits,
        )


def _write_visits_csv(patients: List[Dict[str, Any]], path: Path) -> None:
    """Flatten to one row per visit. Modality vectors are summarized by their mean
    so the table stays readable; the full arrays live in the JSON."""
    import csv

    fieldnames = [
        "patient_id",
        "archetype",
        "label",
        "visit_index",
        "t_days",
        "labs_present",
        "labs_mean",
        "pathology_present",
        "pathology_mean",
        "imaging_present",
        "imaging_mean",
        "genomics_present",
        "text_present",
        "note",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for p in patients:
            for i, visit in enumerate(p["visits"]):
                pres = visit["present"]
                row = {
                    "patient_id": p["patient_id"],
                    "archetype": p["archetype"],
                    "label": p["label"],
                    "visit_index": i,
                    "t_days": visit["t_days"],
                    "labs_present": int(pres["labs"]),
                    "labs_mean": round(float(np.mean(visit["labs"])), 4) if pres["labs"] else "",
                    "pathology_present": int(pres["pathology"]),
                    "pathology_mean": round(float(np.mean(visit["pathology"])), 4) if pres["pathology"] else "",
                    "imaging_present": int(pres["imaging"]),
                    "imaging_mean": round(float(np.mean(visit["imaging"])), 4) if pres["imaging"] else "",
                    "genomics_present": int(pres["genomics"]),
                    "text_present": int(pres["text"]),
                    "note": visit["text"] if pres["text"] else "",
                }
                writer.writerow(row)


def load_cohort(out_dir: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read back a cohort saved by :func:`save_cohort`."""
    out_dir = Path(out_dir)
    traj_path = out_dir / "trajectories.json"
    meta_path = out_dir / "meta.json"
    if not traj_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Could not find trajectories.json / meta.json in {out_dir}. "
            "Run the data generation step first."
        )
    with open(traj_path, "r", encoding="utf-8") as fh:
        patients = json.load(fh)
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    return patients, meta
