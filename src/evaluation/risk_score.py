"""Risk score, trust-adjusted rating, and probability calibration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from src.config import RANDOM_SEED
from src.evaluation.metrics import compute_all_metrics, compute_expected_calibration_error  # noqa: F401 (re-exported)

logger = logging.getLogger(__name__)

CALIBRATION_METHODS = {
    "Raw (Uncalibrated)": "none",
    "Platt Sigmoid Calibration": "sigmoid",
    "Isotonic Regression Calibration": "isotonic",
}


def compute_risk_score(p_fake: float) -> tuple[float, str]:
    """Convert P(fake) to a 0-100 score and tier: LOW below 30, MODERATE below 65, otherwise HIGH."""
    score = round(float(np.clip(p_fake, 0.0, 1.0)) * 100.0, 2)
    tier = "LOW_RISK" if score < 30.0 else "MODERATE_RISK" if score < 65.0 else "HIGH_RISK"
    return score, tier


def compute_trust_adjusted_rating(displayed_rating: float, p_fake: float, reference_rating: float = 3.50) -> float:
    """Pull the displayed star rating towards a reference rating in proportion to P(fake)."""
    p = float(np.clip(p_fake, 0.0, 1.0))
    return float(np.clip(round((1.0 - p) * displayed_rating + p * reference_rating, 2), 1.0, 5.0))


def _fit_calibrated(base_model: BaseEstimator, method: str, X, y, cv: int) -> BaseEstimator:
    model = clone(base_model)
    if method != "none":
        model = CalibratedClassifierCV(estimator=model, method=method, cv=cv)
    return model.fit(X, y)


def evaluate_calibration_methods(
    base_model: BaseEstimator,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_path: str | Path | None = None,
    val_fraction: float = 0.25,
    random_state: int = RANDOM_SEED,
) -> tuple[dict[str, Any], BaseEstimator]:
    """Pick raw, sigmoid or isotonic calibration on development data, then report all on the test set.

    The choice uses only the Brier score on a validation part of the development data. Each method
    is then refitted on all development data; the test set is used for reporting only.
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_dev, y_dev, test_size=val_fraction, random_state=random_state, stratify=y_dev
    )
    val_brier = {
        name: brier_score_loss(y_val, _fit_calibrated(base_model, method, X_tr, y_tr, cv=3).predict_proba(X_val)[:, 1])
        for name, method in CALIBRATION_METHODS.items()
    }
    best_name = min(val_brier, key=val_brier.get)
    logger.info("Calibration selected on development data: %s (Brier %.4f)", best_name, val_brier[best_name])

    models, rows = {}, []
    for name, method in CALIBRATION_METHODS.items():
        models[name] = _fit_calibrated(base_model, method, X_dev, y_dev, cv=5)
        prob = models[name].predict_proba(X_test)[:, 1]
        scores = compute_all_metrics(y_test, (prob >= 0.5).astype(int), prob)
        rows.append({
            "calibration_method": name,
            "dev_val_brier_score": float(val_brier[name]),
            "selected_on_dev": name == best_name,
            **{k: scores[k] for k in ("brier_score", "expected_calibration_error", "roc_auc", "fake_f1")},
        })

    summary = pd.DataFrame(rows)
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_path, index=False)
    result = {"summary_df": summary, "best_method": best_name, "calibration_method_key": CALIBRATION_METHODS[best_name]}
    return result, models[best_name]
