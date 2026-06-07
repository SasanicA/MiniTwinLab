"""A strong classical baseline.

The point of this model is to set a fair bar. It throws away the order of the
visits and just summarizes each patient into one feature vector (means, last
values, how often each modality was present, the static genotype, and so on),
then fits an ordinary scikit-learn classifier. If the fancier temporal models
cannot beat this, they are not earning their keep.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from minitwin.data.synthetic_generator import CONTINUOUS_MODALITIES, MODALITY_ORDER


def build_baseline_features(
    patients: List[Dict[str, Any]], meta: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Flatten each patient into a single feature vector.

    Returns the feature matrix X, the labels y, and the list of feature names so
    the importances can be read back later.
    """
    mods = meta["modalities"]
    feature_names: List[str] = []
    names_built = False

    rows: List[List[float]] = []
    labels: List[int] = []

    for p in patients:
        visits = p["visits"]
        feats: List[float] = []

        # Continuous modalities: mean over observed visits, plus last observed value.
        for name in CONTINUOUS_MODALITIES:
            dim = mods[name]["dim"]
            observed = [np.asarray(v[name], dtype=np.float64) for v in visits if v["present"][name]]
            if observed:
                mean_vec = np.mean(observed, axis=0)
                last_vec = observed[-1]
            else:
                mean_vec = np.zeros(dim)
                last_vec = np.zeros(dim)
            feats.extend(mean_vec.tolist())
            feats.extend(last_vec.tolist())
            if not names_built:
                feature_names.extend([f"{name}_mean_{i}" for i in range(dim)])
                feature_names.extend([f"{name}_last_{i}" for i in range(dim)])

        # Presence rate per modality.
        for name in MODALITY_ORDER:
            present_count = sum(1 for v in visits if v["present"][name])
            feats.append(present_count / len(visits))
            if not names_built:
                feature_names.append(f"{name}_presence_rate")

        # Genomics: the (static) genotype, taken from the first visit where it was measured.
        nf = mods["genomics"]["n_fields"]
        geno = None
        for v in visits:
            if v["present"]["genomics"]:
                geno = np.asarray(v["genomics"], dtype=np.float64)
                break
        if geno is None:
            geno = np.zeros(nf)
        feats.extend(geno.tolist())
        if not names_built:
            feature_names.extend([f"genomics_field_{i}" for i in range(nf)])

        # Text: mean bag-of-words counts over observed notes.
        vocab_size = mods["text"]["vocab_size"]
        text_obs = [np.asarray(v["text_counts"], dtype=np.float64) for v in visits if v["present"]["text"]]
        text_mean = np.mean(text_obs, axis=0) if text_obs else np.zeros(vocab_size)
        feats.extend(text_mean.tolist())
        if not names_built:
            feature_names.extend([f"text_{w}" for w in meta["text_vocab"]])

        # A few global summaries of the trajectory itself.
        times = np.array([v["t_days"] for v in visits], dtype=np.float64)
        n_visits = len(visits)
        total_time = float(times[-1] - times[0]) / 365.0 if n_visits > 1 else 0.0
        mean_dt = float(np.mean(np.diff(times))) / 365.0 if n_visits > 1 else 0.0
        feats.extend([float(n_visits), total_time, mean_dt])
        if not names_built:
            feature_names.extend(["n_visits", "total_time_years", "mean_dt_years"])

        names_built = True
        rows.append(feats)
        labels.append(int(p["label"]))

    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, feature_names


class BaselineModel:
    """Thin wrapper around a scikit-learn classifier with a stable interface."""

    def __init__(self, kind: str = "random_forest", seed: int = 42):
        self.kind = kind
        self.seed = seed
        if kind == "random_forest":
            # n_jobs is deliberately 1. The dataset here is small enough that a
            # single-threaded fit takes a second or two, and forcing one worker
            # avoids joblib spawning extra processes, which on Windows can stall
            # for a long time and look like the program has hung.
            self.model = RandomForestClassifier(
                n_estimators=300,
                random_state=seed,
                class_weight="balanced",
                n_jobs=1,
            )
        elif kind == "logistic_regression":
            self.model = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000, class_weight="balanced", random_state=seed
                        ),
                    ),
                ]
            )
        else:
            raise ValueError(f"Unknown baseline kind: {kind}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaselineModel":
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of the positive class."""
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self) -> np.ndarray:
        """Return a normalized importance per feature.

        For the random forest this is the impurity-based importance. For logistic
        regression it is the magnitude of the (standardized) coefficients. Both are
        normalized to sum to 1 so they are comparable.
        """
        if self.kind == "random_forest":
            imp = np.asarray(self.model.feature_importances_, dtype=np.float64)
        else:
            coef = self.model.named_steps["clf"].coef_.ravel()
            imp = np.abs(coef)
        total = imp.sum()
        if total > 0:
            imp = imp / total
        return imp
