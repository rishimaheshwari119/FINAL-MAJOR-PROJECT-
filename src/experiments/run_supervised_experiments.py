"""Run the supervised experiments: legacy reproduction, development CV, and the final holdout test.

The holdout is never used to choose or rank models; that is what the development CV is for.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import (
    ALL_STRUCTURED_FEATURES,
    EXPERIMENT_DIR,
    FEATURE_COMBOS,
    IMAGE_FEATURES,
    MODEL_DIR,
    NETWORK_FEATURES,
    REVIEW_FEATURES,
    TARGET,
)
from src.data.data_loader import load_product_data, load_text_data, split_dev_test
from src.models.pipeline import (
    build_named_pipeline,
    fit_and_score,
    log_experiment_result,
    run_cv_experiment,
    run_legacy_experiment,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_experiments")

LEGACY_GROUPS = {
    "review_only": REVIEW_FEATURES,
    "image_only": IMAGE_FEATURES,
    "network_only": NETWORK_FEATURES,
    "top2_network": ["eigenvector_cent", "clustering_coef"],
    "all_structured": ALL_STRUCTURED_FEATURES,
    "text_only": None,  # every text column
}
CV_MODELS = ["logistic_regression", "random_forest", "svm_rbf", "xgboost", "lightgbm", "catboost"]
HOLDOUT_MODELS = [
    "dummy", "logistic_regression", "random_forest", "svm_linear", "svm_rbf",
    "xgboost", "lightgbm", "catboost", "stacking",
]
TEXT_MODELS = ["dummy", "logistic_regression", "random_forest", "svm_rbf", "xgboost", "lightgbm"]
SAVED_MODELS = {"random_forest", "xgboost", "catboost", "stacking"}


def run_legacy_suite(df: pd.DataFrame, df_text: pd.DataFrame) -> None:
    """Reproduce the original classification.py experiments."""
    for group, features in LEGACY_GROUPS.items():
        data = df_text if group == "text_only" else df
        for name, metrics in run_legacy_experiment(data, features).items():
            log_experiment_result(f"legacy_{group}", f"legacy_{name}", group, metrics)
            print(f"[legacy_{group}] {name:20s} | AUC: {metrics['roc_auc']:.4f} | Fake F1: {metrics['fake_f1']:.4f}")


def run_cross_validation_suite(df_dev: pd.DataFrame) -> None:
    """5-fold CV, repeated twice, on development data."""
    rows = []
    for group, features in FEATURE_COMBOS.items():
        for name in CV_MODELS:
            res = run_cv_experiment(df_dev, features, name)
            scores = {f"{m}_{s}": res[f"{m}_{s}"] for m in ("roc_auc", "fake_f1", "accuracy", "pr_auc") for s in ("mean", "std")}
            rows.append({"experiment_id": f"cv_{group}", "model": name, "feature_group": group, **scores})
            print(
                f"[cv_{group:20s}] {name:20s} | AUC: {res['roc_auc_mean']:.4f} ± {res['roc_auc_std']:.4f} | "
                f"Fake F1: {res['fake_f1_mean']:.4f} ± {res['fake_f1_std']:.4f}"
            )
    pd.DataFrame(rows).to_csv(EXPERIMENT_DIR / "CV_RESULTS_SUMMARY.csv", index=False)


def run_holdout_suite(df: pd.DataFrame, df_text: pd.DataFrame) -> None:
    """Train on development data, score once on the holdout, and save the pipelines the API serves."""
    text_features = [c for c in df_text.columns if c not in (TARGET, "product_ID")]
    experiments = [
        (group, df, features, HOLDOUT_MODELS)
        for group, features in {**FEATURE_COMBOS, "network_only": NETWORK_FEATURES}.items()
    ]
    experiments.append(("text_only", df_text, text_features, TEXT_MODELS))

    for group, data, features, models in experiments:
        dev, test = split_dev_test(data)
        for name in models:
            res = fit_and_score(build_named_pipeline(name), dev[features], dev[TARGET], test[features], test[TARGET])
            log_experiment_result(f"improved_{group}", name, group, res)
            print(f"[{group:22s}] {name:20s} | AUC: {res['roc_auc']:.4f} | Fake F1: {res['fake_f1']:.4f}")
            if group != "text_only" and name in SAVED_MODELS:
                joblib.dump(res["pipeline"], MODEL_DIR / f"{group}_{name}_pipeline.joblib")


def main() -> None:
    df, df_text = load_product_data(), load_text_data()
    run_legacy_suite(df, df_text)
    run_cross_validation_suite(split_dev_test(df)[0])
    run_holdout_suite(df, df_text)


if __name__ == "__main__":
    main()
