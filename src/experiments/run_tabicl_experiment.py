"""Evaluate TabICLv2 on the same dev folds and holdout split as every other model.

TabICLv2 is a transformer pretrained on synthetic tables. It is not trained on this data:
it reads the labelled rows as context and predicts new rows in one forward pass.

Usage:
    python src/experiments/run_tabicl_experiment.py cv        # dev cross-validation only
    python src/experiments/run_tabicl_experiment.py holdout   # final test, saves the model
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import EXPERIMENT_DIR, FEATURE_COMBOS, MODEL_DIR
from src.data.data_loader import load_product_data, split_dev_test
from src.models.pipeline import log_experiment_result, run_cv_experiment, run_single_experiment

MODEL = "tabicl"
BASELINE = "catboost"  # best earlier model by development CV
FOLD_METRICS = ["fake_f1", "roc_auc", "pr_auc", "brier_score", "expected_calibration_error"]
CV_CSV = EXPERIMENT_DIR / "CV_RESULTS_SUMMARY.csv"
RESULTS_CSV = EXPERIMENT_DIR / "EXPERIMENT_RESULTS.csv"


def drop_previous(path: Path) -> pd.DataFrame:
    """Return the CSV without earlier TabICL rows, so reruns replace instead of duplicate."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)  # text keeps other rows byte-identical
    return df[df["model"] != MODEL]


def cv_group(dev: pd.DataFrame, group: str, model: str) -> dict:
    res = run_cv_experiment(dev, FEATURE_COMBOS[group], model)
    return {**res, "experiment_id": f"cv_{group}", "model": model, "feature_group": group}


def run_cv() -> None:
    dev, _ = split_dev_test(load_product_data())
    results = joblib.Parallel(n_jobs=len(FEATURE_COMBOS))(
        joblib.delayed(cv_group)(dev, group, model) for group in FEATURE_COMBOS for model in (MODEL, BASELINE)
    )
    previous = drop_previous(CV_CSV)
    rows = pd.DataFrame([r for r in results if r["model"] == MODEL])[previous.columns]
    pd.concat([previous, rows]).to_csv(CV_CSV, index=False)

    # Per-fold scores of both models on identical folds, for a paired comparison
    folds = [
        {"feature_group": r["feature_group"], "model": r["model"], "fold": i, **{k: fold[k] for k in FOLD_METRICS}}
        for r in results for i, fold in enumerate(r["fold_metrics"])
    ]
    folds = pd.DataFrame(folds)
    folds.to_csv(EXPERIMENT_DIR / "TABICL_VS_CATBOOST_FOLDS.csv", index=False)
    print(folds.groupby(["feature_group", "model"])[FOLD_METRICS].mean().round(4).to_string())


def run_holdout() -> None:
    df = load_product_data()
    drop_previous(RESULTS_CSV).to_csv(RESULTS_CSV, index=False, lineterminator="\r\n")
    for group, features in FEATURE_COMBOS.items():
        res = run_single_experiment(df, features, MODEL)
        log_experiment_result(f"improved_{group}", MODEL, group, res)
        print(f"{group}: Fake F1 {res['fake_f1']:.4f}, ROC-AUC {res['roc_auc']:.4f}", flush=True)
        if group == "review_network_image":
            joblib.dump(res["pipeline"], MODEL_DIR / f"{group}_{MODEL}_pipeline.joblib")


if __name__ == "__main__":
    {"cv": run_cv, "holdout": run_holdout}[sys.argv[1]]()
