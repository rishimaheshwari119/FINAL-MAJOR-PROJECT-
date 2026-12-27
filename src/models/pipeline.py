"""Fit, score, cross-validate and log models with one shared code path."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CV_REPEATS, CV_SPLITS, EXPERIMENT_DIR, RANDOM_SEED, TARGET, TEST_SIZE
from src.evaluation.metrics import compute_all_metrics
from src.models.classifiers import LEGACY_MODELS, get_legacy_model, get_model

SCALED_MODELS = {"dummy", "logistic_regression", "svm_linear", "svm_rbf", "stacking"}

CV_METRICS = [
    "accuracy", "fake_precision", "fake_recall", "fake_f1", "genuine_precision", "genuine_recall",
    "genuine_f1", "macro_f1", "weighted_f1", "specificity", "roc_auc", "pr_auc", "brier_score",
    "train_time_s", "inference_time_s",
]
LOGGED_METRICS = [
    "accuracy", "fake_precision", "fake_recall", "fake_f1", "macro_f1", "weighted_f1", "roc_auc",
    "pr_auc", "brier_score", "specificity", "sensitivity", "train_time_s", "inference_time_s",
]


def build_pipeline(model: BaseEstimator, scale: bool = True) -> Pipeline:
    """Wrap a model in a Pipeline, with a StandardScaler in front if `scale`."""
    scaler = [("scaler", StandardScaler())] if scale else []
    return Pipeline([*scaler, ("classifier", model)])


def build_named_pipeline(model_name: str, scale: bool | None = None, **model_kwargs: Any) -> Pipeline:
    """Build a pipeline by model name; by default only models that need scaling get it."""
    if scale is None:
        scale = model_name in SCALED_MODELS
    return build_pipeline(get_model(model_name, **model_kwargs), scale=scale)


def fit_and_score(pipeline: Pipeline, X_train, y_train, X_test, y_test) -> dict[str, Any]:
    """Fit on train, predict test, and return metrics, timings, sizes and predictions."""
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    t1 = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    t2 = time.perf_counter()
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        **compute_all_metrics(y_test, y_pred, y_prob),
        "train_time_s": t1 - t0,
        "inference_time_s": t2 - t1,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "pipeline": pipeline,
        "y_test": np.asarray(y_test),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def run_legacy_experiment(
    df: pd.DataFrame, features: list[str] | None = None, experiment_name: str = "legacy_experiment"
) -> dict[str, dict[str, Any]]:
    """Reproduce the original classification.py: unstratified 80/20 split, scaling for every model."""
    X = df.drop(columns=["product_ID", TARGET]) if features is None else df[features]
    split = train_test_split(X, df[TARGET], test_size=0.20, random_state=42)
    X_train, X_test, y_train, y_test = split
    return {
        name: {
            **fit_and_score(build_pipeline(get_legacy_model(name)), X_train, y_train, X_test, y_test),
            "experiment_name": experiment_name,
            "model_name": name,
            "is_legacy": True,
        }
        for name in LEGACY_MODELS
    }


def run_single_experiment(
    df: pd.DataFrame,
    features: list[str],
    model_name: str,
    *,
    stratify: bool = True,
    scale: bool | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    experiment_id: str = "exp_single",
    **model_kwargs: Any,
) -> dict[str, Any]:
    """Train on the development split and score once on the holdout split."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[TARGET], test_size=test_size, random_state=random_state,
        stratify=df[TARGET] if stratify else None,
    )
    pipeline = build_named_pipeline(model_name, scale, **model_kwargs)
    return {
        **fit_and_score(pipeline, X_train, y_train, X_test, y_test),
        "experiment_id": experiment_id,
        "model_name": model_name,
        "feature_group": experiment_id,
    }


def run_cv_experiment(
    df: pd.DataFrame,
    features: list[str],
    model_name: str,
    *,
    n_splits: int = CV_SPLITS,
    n_repeats: int = CV_REPEATS,
    scale: bool | None = None,
    random_state: int = RANDOM_SEED,
    experiment_id: str = "exp_cv",
    **model_kwargs: Any,
) -> dict[str, Any]:
    """Repeated stratified CV: mean and std of each metric, plus the per-fold metrics."""
    X, y = df[features], df[TARGET]
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    folds = []
    for train, val in cv.split(X, y):
        pipeline = build_named_pipeline(model_name, scale, **model_kwargs)
        result = fit_and_score(pipeline, X.iloc[train], y.iloc[train], X.iloc[val], y.iloc[val])
        del result["pipeline"]  # not needed after scoring, and large
        folds.append(result)

    summary: dict[str, Any] = {"experiment_id": experiment_id, "model_name": model_name, "n_folds": len(folds)}
    for metric in CV_METRICS:
        values = [fold[metric] for fold in folds]
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values))
    return {**summary, "fold_metrics": folds}


def log_experiment_result(
    experiment_id: str, model: str, feature_group: str, metrics: dict[str, Any], results_csv: Path | None = None
) -> None:
    """Append one result row to EXPERIMENT_RESULTS.csv."""
    path = results_csv or EXPERIMENT_DIR / "EXPERIMENT_RESULTS.csv"
    values = {**metrics, "sensitivity": metrics["fake_recall"]}
    row = {
        "experiment_id": experiment_id,
        "model": model,
        "feature_group": feature_group,
        **{name: f"{values[name]:.4f}" for name in LOGGED_METRICS},
        "n_train": metrics["n_train"],
        "n_test": metrics["n_test"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
