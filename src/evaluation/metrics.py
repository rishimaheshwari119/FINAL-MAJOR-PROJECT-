"""Classification metrics used everywhere in the project. The positive class (1) is "fake"."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Average gap between predicted probability and actual fake rate over equal-width bins."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.clip(np.digitize(y_prob, np.linspace(0.0, 1.0, n_bins + 1)) - 1, 0, n_bins - 1)
    return float(sum(
        np.mean(bins == b) * abs(y_true[bins == b].mean() - y_prob[bins == b].mean()) for b in np.unique(bins)
    ))


def area_under_risk_coverage(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Average error rate when only the most certain 1, 2, ..., all products are decided. Lower is better."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    wrong = ((y_prob >= 0.5) != (y_true == 1))[np.argsort(-np.abs(y_prob - 0.5), kind="stable")]
    return float((np.cumsum(wrong) / np.arange(1, len(wrong) + 1)).mean())


def extra_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Metrics that F1 and ROC-AUC miss: all four outcomes, both classes equally, and trust in the scores."""
    y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
    return {
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "aurc": area_under_risk_coverage(y_true, y_prob),
    }


def matthews_from_rates(precision: pd.Series, recall: pd.Series, specificity: pd.Series, n: pd.Series) -> pd.Series:
    """Matthews correlation for saved results that hold rates but no confusion counts."""
    false_alarm = 1 - specificity
    fakes = (n * precision * false_alarm / (recall * (1 - precision) + precision * false_alarm)).round()
    tp, tn = (recall * fakes).round(), (specificity * (n - fakes)).round()
    fp, fn = n - fakes - tn, fakes - tp
    return (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    """Return every metric the project reports; probability metrics are None without `y_prob`."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(n) for n in cm.ravel())
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    has_prob = y_prob is not None

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "fake_precision": float(precision[1]),
        "fake_recall": float(recall[1]),
        "fake_f1": float(f1[1]),
        "genuine_precision": float(precision[0]),
        "genuine_recall": float(recall[0]),
        "genuine_f1": float(f1[0]),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "specificity": float(recall[0]),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": cm.tolist(),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_prob else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_prob else None,
        "brier_score": float(brier_score_loss(y_true, y_prob)) if has_prob else None,
        "expected_calibration_error": compute_expected_calibration_error(y_true, y_prob) if has_prob else None,
    }
