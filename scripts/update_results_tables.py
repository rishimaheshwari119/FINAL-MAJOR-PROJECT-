#!/usr/bin/env python3
"""Rebuild every results table in the docs from the result files and saved models.

Tables live between `<!-- results:NAME -->` and `<!-- /results:NAME -->` markers.
Run after any experiment:  PYTHONPATH=. python scripts/update_results_tables.py
"""

import re

import joblib
import pandas as pd

from src.api.main import DEFAULT_MODEL, MODEL_REGISTRY
from src.config import EXPERIMENT_DIR, MODEL_DIR, PROJECT_ROOT, TARGET
from src.data.data_loader import load_product_data, split_dev_test
from src.evaluation.metrics import compute_all_metrics

DOCS = [
    "README.md",
    "FINAL_TECHNICAL_STATUS.md",
    "docs/MODEL_REGISTRY.md",
    "docs/ACADEMIC_RESEARCH_REPORT.md",
]


def saved_model_metrics() -> pd.DataFrame:
    """Score every registered model on the untouched holdout."""
    _, test = split_dev_test(load_product_data())
    rows = []
    for name, info in MODEL_REGISTRY.items():
        prob = joblib.load(MODEL_DIR / info["filename"]).predict_proba(test[info["required_features"]])[:, 1]
        metrics = compute_all_metrics(test[TARGET], (prob >= 0.5).astype(int), prob)
        rows.append({"model": name, "features": len(info["required_features"]), **metrics})
    return pd.DataFrame(rows).drop(columns="confusion_matrix")


def markdown(df: pd.DataFrame, columns: dict[str, str]) -> str:
    """Render the chosen columns as a markdown table; floats get 4 decimals."""
    def cell(value) -> str:
        if pd.isna(value):
            return "—"
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(columns.values()) + " |", "|" + " :--- |" * len(columns)]
    lines += ["| " + " | ".join(cell(row[c]) for c in columns) + " |" for _, row in df.iterrows()]
    return "\n".join(lines)


def build_tables() -> dict[str, str]:
    saved = saved_model_metrics()
    saved.to_csv(EXPERIMENT_DIR / "SAVED_MODEL_HOLDOUT_METRICS.csv", index=False)

    results = pd.read_csv(EXPERIMENT_DIR / "FINAL_EXPERIMENT_RESULTS.csv")
    ranked = results.dropna(subset=["cv_fake_f1"]).sort_values("cv_fake_f1", ascending=False)
    cv = pd.read_csv(EXPERIMENT_DIR / "CV_RESULTS_SUMMARY.csv")
    cv = cv[cv["feature_group"] == "review_network_image"].sort_values("fake_f1_mean", ascending=False)
    scores = {"accuracy": "Accuracy", "fake_f1": "Fake F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    calibration = {"brier_score": "Brier", "expected_calibration_error": "ECE (10-bin)"}
    return {
        "models": markdown(ranked, {"model": "Model", "feature_group": "Features", "cv_fake_f1": "Dev CV Fake F1",
                                    **scores, "brier_score": "Brier"}),
        "cv": markdown(cv, {"model": "Model", "fake_f1_mean": "Fake F1", "fake_f1_std": "± std", "roc_auc_mean": "ROC-AUC",
                            "roc_auc_std": "± std", "pr_auc_mean": "PR-AUC", "accuracy_mean": "Accuracy"}),
        "saved_models": markdown(saved, {"model": "Model", "features": "Feature count", **scores, **calibration}),
        "extra": markdown(pd.read_csv(EXPERIMENT_DIR / "EXTRA_METRICS.csv"),
                          {"model": "Model", "mcc": "MCC", "balanced_accuracy": "Balanced accuracy", "pr_auc": "PR-AUC",
                           "log_loss": "Log loss", "aurc": "AURC"}),
        "review_rules": markdown(
            pd.read_csv(EXPERIMENT_DIR / "REVIEW_RULE_TEST.csv").query("model_name == @DEFAULT_MODEL"),
            {"rule": "Rule", "accuracy_decided": "Accuracy when it decides", "runs_reaching_target": "Runs that reach 90%",
             "review_share": "Sent to a person", "false_alarm_rate": "False alarms", "missed_rate": "Missed fakes"}),
        "graph": markdown(pd.read_csv(EXPERIMENT_DIR / "GRAPH_ML_BENCHMARK.csv"), {"model": "Method", **scores}),
        "calibration": markdown(pd.read_csv(EXPERIMENT_DIR / "CALIBRATION_EVALUATION.csv"),
                                {"calibration_method": "Method", **calibration, "roc_auc": "ROC-AUC", "fake_f1": "Fake F1"}),
    }


def main() -> None:
    tables = build_tables()
    for doc in DOCS:
        path = PROJECT_ROOT / doc
        text = re.sub(
            r"(<!-- results:(\w+) -->\n).*?(<!-- /results:\2 -->)",
            lambda m: f"{m[1]}{tables[m[2]]}\n{m[3]}",
            path.read_text(encoding="utf-8"),
            flags=re.S,
        )
        path.write_text(text, encoding="utf-8")
        print("updated", doc)


if __name__ == "__main__":
    main()
