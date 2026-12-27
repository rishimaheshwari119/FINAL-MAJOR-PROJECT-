"""Tune models with Optuna on development data, then score each once on the holdout and save it."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_STRUCTURED_FEATURES, EXPERIMENT_DIR, MODEL_DIR, RANDOM_SEED, TARGET
from src.data.data_loader import load_product_data, split_dev_test
from src.models.pipeline import build_named_pipeline, fit_and_score
from src.models.tuning import SEARCH_SPACES, tune_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")


def main() -> None:
    dev, test = split_dev_test(load_product_data())
    X_dev, X_test = dev[ALL_STRUCTURED_FEATURES], test[ALL_STRUCTURED_FEATURES]
    best = {
        "metadata": {
            "protocol": "Strict 80/20 train/test split. Tuning strictly on 80% dev data via 5-fold CV.",
            "dev_samples": len(dev),
            "test_samples": len(test),
            "random_seed": RANDOM_SEED,
            "feature_set": "review_network_image (28 features)",
        }
    }
    rows = []
    for name in SEARCH_SPACES:
        best[name] = tune_model(name, X_dev, dev[TARGET])
        pipeline = build_named_pipeline(name, **best[name]["params"])
        res = fit_and_score(pipeline, X_dev, dev[TARGET], X_test, test[TARGET])
        joblib.dump(res["pipeline"], MODEL_DIR / f"tuned_{name}_pipeline.joblib")
        scores = {k: v for k, v in res.items() if k not in ("pipeline", "y_test", "y_pred", "y_prob")}
        rows.append({"model": name, "feature_group": "review_network_image", "cv_dev_score": best[name]["best_score"], **scores})
        print(f"{name:15s} | Dev CV F1: {best[name]['best_score']:.4f} | Test AUC: {res['roc_auc']:.4f} | Test F1: {res['fake_f1']:.4f}")

    (EXPERIMENT_DIR / "BEST_HYPERPARAMETERS.json").write_text(json.dumps(best, indent=2))
    pd.DataFrame(rows).to_csv(EXPERIMENT_DIR / "TUNED_MODELS_FINAL_TEST_EVAL.csv", index=False)


if __name__ == "__main__":
    main()
