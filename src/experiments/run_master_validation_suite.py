"""Run the class-imbalance, temporal-feature and calibration studies, then rebuild the registry."""

from __future__ import annotations

import logging
import runpy
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_STRUCTURED_FEATURES, EXPERIMENT_DIR, RANDOM_SEED, REVIEW_NETWORK_FEATURES, TARGET
from src.data.data_loader import load_product_data, split_dev_test
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.risk_score import evaluate_calibration_methods
from src.features.temporal import evaluate_temporal_feature_impact

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")


def run_class_imbalance_study(df_dev: pd.DataFrame, df_test: pd.DataFrame) -> pd.DataFrame:
    """Compare no balancing, class weights and SMOTE. SMOTE only ever sees training rows."""
    X_dev, X_test = df_dev[REVIEW_NETWORK_FEATURES].values, df_test[REVIEW_NETWORK_FEATURES].values
    y_dev, y_test = df_dev[TARGET].values, df_test[TARGET].values
    fake_weight = (y_dev == 0).sum() / (y_dev == 1).sum()
    seed = {"random_state": RANDOM_SEED}

    def models(balanced: bool) -> dict:
        weight = "balanced" if balanced else None
        return {
            "Logistic Regression": LogisticRegression(max_iter=500, class_weight=weight, **seed),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, class_weight=weight, n_jobs=-1, **seed),
            "XGBoost": xgb.XGBClassifier(eval_metric="logloss", scale_pos_weight=fake_weight if balanced else 1.0, n_estimators=100, **seed),
        }

    strategies = [
        ("No Balancing (Baseline)", False, []),
        ("Cost-Sensitive Class Weights", True, []),
        ("SMOTE (In-Fold Oversampling)", False, [("smote", SMOTE(**seed))]),
    ]
    rows = []
    for name in models(False):
        for strategy, balanced, resampler in strategies:
            pipe = Pipeline([("scaler", StandardScaler()), *resampler, ("clf", models(balanced)[name])])
            prob = pipe.fit(X_dev, y_dev).predict_proba(X_test)[:, 1]
            metrics = compute_all_metrics(y_test, (prob >= 0.5).astype(int), prob)
            rows.append({**metrics, "model": name, "imbalance_strategy": strategy})

    study = pd.DataFrame(rows)
    study.to_csv(EXPERIMENT_DIR / "CLASS_IMBALANCE_BENCHMARK.csv", index=False)
    return study


def main() -> None:
    df = load_product_data()
    df_dev, df_test = split_dev_test(df)

    study = run_class_imbalance_study(df_dev, df_test)
    print(study[["model", "imbalance_strategy", "roc_auc", "fake_f1", "fake_recall"]].to_string(index=False))

    temporal = evaluate_temporal_feature_impact(df)["comparison_df"]
    print(temporal[["feature_set", "accuracy", "roc_auc", "fake_f1"]].to_string(index=False))

    scaler = StandardScaler().fit(df_dev[ALL_STRUCTURED_FEATURES])
    model = xgb.XGBClassifier(eval_metric="logloss", random_state=RANDOM_SEED, n_estimators=100, max_depth=5)
    calibration, _ = evaluate_calibration_methods(
        model,
        scaler.transform(df_dev[ALL_STRUCTURED_FEATURES]), df_dev[TARGET].values,
        scaler.transform(df_test[ALL_STRUCTURED_FEATURES]), df_test[TARGET].values,
        output_path=EXPERIMENT_DIR / "CALIBRATION_EVALUATION.csv",
    )
    print(calibration["summary_df"].to_string(index=False))

    runpy.run_path(str(project_root / "build_experiment_registry.py"), run_name="__main__")


if __name__ == "__main__":
    main()
