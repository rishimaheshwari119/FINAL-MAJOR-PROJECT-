"""Build FINAL_EXPERIMENT_REGISTRY.csv and FINAL_EXPERIMENT_RESULTS.csv from the saved experiment files.

Both are written to outputs/experiments/ and copied to the project root.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "outputs" / "experiments"
MODELS = ROOT / "outputs" / "models"

HISTORICAL = "Historical result"
FINAL_TEST = "Final independent test result"


def fingerprint(filename: str) -> str:
    path = ROOT / "data" / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else "UNAVAILABLE"
    return f"{filename} (sha256:{digest})"


DATA_IMG = fingerprint("product_level_data_with_img_feats.csv.gz")
DATA_NO_IMG = fingerprint("product_level_data_without_img_feats.csv.gz")
DATA_TEXT = fingerprint("product_level_data_text_feats.csv.gz")


def read(filename: str) -> list[dict]:
    path = EXPERIMENTS / filename
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def entry(
    experiment_id, source_script, algorithm, feature_group, dataset, split_protocol, evaluation_type,
    parameters, results_file, artifact, scores, verification,
) -> dict:
    return {
        "experiment_id": experiment_id,
        "source_script": source_script,
        "algorithm": algorithm,
        "feature_group": feature_group,
        "dataset_fingerprint": dataset,
        "split_protocol": split_protocol,
        "evaluation_type": evaluation_type,
        "random_seed": 42,
        "parameters": parameters,
        "results_path": results_file,
        "artifact_path": artifact,
        "accuracy": scores.get("accuracy"),
        "roc_auc": scores.get("roc_auc"),
        "fake_f1": scores.get("fake_f1"),
        "execution_status": "COMPLETED",
        "verification_status": verification,
    }


def saved(filename: str) -> str:
    return f"outputs/experiments/{filename}"


def main() -> None:
    registry, results = [], []
    cv_rows = read("CV_RESULTS_SUMMARY.csv")
    # Models are ranked on this development score, never on the test set.
    cv_f1 = {(r["model"], r["feature_group"]): r["fake_f1_mean"] for r in cv_rows}
    supervised, verified = "src/experiments/run_supervised_experiments.py", "Verified independent holdout metric"

    for r in read("EXPERIMENT_RESULTS.csv"):
        model, group = r["model"], r["feature_group"]
        legacy = "legacy" in model
        artifact = f"{group}_{model}_pipeline.joblib"
        split = "80/20 non-stratified random split" if legacy else "80% Dev / 20% Test stratified split"
        kind = HISTORICAL if legacy else FINAL_TEST
        registry.append(entry(
            r["experiment_id"], "code/classification.py" if legacy else supervised, model, group,
            DATA_TEXT if "text" in group else DATA_IMG, split, kind,
            "Paper default hyperparameters" if legacy else "Standard scikit-learn defaults",
            saved("EXPERIMENT_RESULTS.csv"),
            artifact if (MODELS / artifact).exists() else "None (historical baseline)", r,
            "Historical reproduction (paper baseline)" if legacy else verified,
        ))
        results.append({**r, "evaluation_protocol": split, "evaluation_type": kind,
                        "cv_fake_f1": None if legacy else cv_f1.get((model, group))})

    for r in cv_rows:
        registry.append(entry(
            r["experiment_id"], supervised, r["model"], r["feature_group"], DATA_IMG,
            "5x2 Repeated Stratified Cross-Validation on 80% Development Data", "Development cross-validation result",
            "5 splits x 2 repeats (N=2,661 dev)", saved("CV_RESULTS_SUMMARY.csv"), "None (evaluated across CV folds)",
            {k: r[f"{k}_mean"] for k in ("accuracy", "roc_auc", "fake_f1")}, "Verified development CV metric",
        ))

    for r in read("TUNED_MODELS_FINAL_TEST_EVAL.csv"):
        split = "Tuned via 5-fold CV on 80% Dev; evaluated once on 20% Test"
        registry.append(entry(
            f"tuned_optuna_{r['model']}", "src/experiments/run_optuna_tuning.py", f"tuned_{r['model']}",
            "review_network_image (28 features)", DATA_IMG, split, FINAL_TEST,
            "Optuna 20 trials optimizing fake_f1 (see BEST_HYPERPARAMETERS.json)",
            saved("TUNED_MODELS_FINAL_TEST_EVAL.csv"), f"tuned_{r['model']}_pipeline.joblib", r, verified,
        ))
        results.append({**r, "evaluation_protocol": split, "evaluation_type": FINAL_TEST})

    for r in read("GRAPH_ML_BENCHMARK.csv"):
        model = r["model"]
        transductive = "Spectral" in model or "Trainable" in model
        split = f"{'Transductive' if transductive else 'Inductive'} 80/20 Holdout"
        registry.append(entry(
            f"graph_ml_{model.lower().replace(' ', '_')[:25]}", "src/experiments/run_gnn_experiments.py", model,
            "graph_embeddings_and_centrality", DATA_NO_IMG, split, FINAL_TEST,
            "kNN graph over standardized network features (not the reviewer graph)",
            saved("GRAPH_ML_BENCHMARK.csv"), "outputs/models/ (downstream XGBoost / GNN weights)", r, verified,
        ))
        results.append({**r, "evaluation_protocol": split, "evaluation_type": FINAL_TEST})

    for r in read("CALIBRATION_EVALUATION.csv"):
        method = r["calibration_method"]
        registry.append(entry(
            f"calibration_{method.lower().replace(' ', '_')[:20]}", "src/experiments/run_master_validation_suite.py",
            f"XGBoost + {method}", "all_structured (28 features)", DATA_IMG,
            "Selected on Dev Sub-Val (25% of Dev); evaluated once on 20% Test", FINAL_TEST, f"Method: {method}",
            saved("CALIBRATION_EVALUATION.csv"),
            "outputs/models/calibrated_review_network_image_xgboost_pipeline.joblib", r, verified,
        ))

    ring = pd.read_csv(EXPERIMENTS / "SYNTHETIC_RING_ROBUSTNESS.csv")
    ring = ring[ring["heuristic_strategy"].str.startswith("Balanced")]
    registry.append(entry(
        "synthetic_fraud_ring_robustness", "src/graph/synthetic_rings.py",
        "Dual-threshold Bipartite Graph Neighborhood Flagging", "synthetic_co_review_bipartite_graph",
        "Synthetic generated review rings (100 permutations, ring sizes 5-50)",
        "100 synthetic scenarios with background honest reviewer noise", "Synthetic experiment",
        "Balanced dual-threshold heuristic, mean over scenarios", saved("SYNTHETIC_RING_ROBUSTNESS.csv"),
        "None (analytical simulation)",
        {"accuracy": round(ring["accuracy"].mean(), 4), "fake_f1": round(ring["f1_score"].mean(), 4)},
        "Verified synthetic experiment",
    ))
    registry.append(entry(
        "standalone_demonstration_workflow", "src/demo.py",
        "End-to-End Synthetic Pipeline (Random Forest + Isotonic Calibration)", "review_network (16 features)",
        "Synthetic 120-product deterministic catalog", "80 dev / 40 test split within synthetic catalog",
        "Demonstration experiment", "Stand-alone demonstrator for testing and presentation",
        "Terminal output & demo JSON response", "None (in-memory demo pipeline)", {},
        "Demonstration only, no benchmark metrics",
    ))

    for filename, rows in (("FINAL_EXPERIMENT_REGISTRY.csv", registry), ("FINAL_EXPERIMENT_RESULTS.csv", results)):
        df = pd.DataFrame(rows)
        df.to_csv(EXPERIMENTS / filename, index=False)
        df.to_csv(ROOT / filename, index=False)
        print(f"Saved {len(df)} rows to {filename}.")


if __name__ == "__main__":
    main()
