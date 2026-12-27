"""Measure how much each feature matters to the saved XGBoost model, using SHAP."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_STRUCTURED_FEATURES, FIGURE_DIR, MODEL_DIR, TARGET
from src.data.data_loader import load_product_data
from src.evaluation.explainability import compute_shap_explanations

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("shap_experiment")


def main():
    logger.info("Loading product dataset...")
    df = load_product_data(with_images=True)
    X = df[ALL_STRUCTURED_FEATURES]
    y = df[TARGET]

    model_path = MODEL_DIR / "review_network_image_xgboost_pipeline.joblib"
    if not model_path.exists():
        logger.warning("Pipeline %s not found. Training a fresh XGBoost model...", model_path)
        import xgboost as xgb
        model = xgb.XGBClassifier(eval_metric="logloss", random_state=42)
        model.fit(X, y)
    else:
        pipeline = joblib.load(model_path)
        model = pipeline.named_steps["classifier"] if hasattr(pipeline, "named_steps") else pipeline

    # 1,000 products are enough for a stable ranking
    sample_X = X.sample(n=min(1000, len(X)), random_state=42)
    res = compute_shap_explanations(model, sample_X, ALL_STRUCTURED_FEATURES)

    imp_df = res["feature_importance_df"]
    print("\n" + "=" * 60)
    print("SHAP GLOBAL FEATURE IMPORTANCES (TOP 15):")
    print("=" * 60)
    print(imp_df.head(15).to_string(index=False))

    # Check network feature group total percentage
    network_feats = ["w_degree", "pagerank", "clustering_coef", "eigenvector_cent"]
    net_imp = imp_df[imp_df["feature"].isin(network_feats)]["percent_importance"].sum()
    print("\n" + "=" * 60)
    print(f"TOTAL NETWORK FEATURE IMPORTANCE: {net_imp:.2f}%")
    w_deg_imp = imp_df[imp_df["feature"] == "w_degree"]["percent_importance"].values
    if len(w_deg_imp) > 0:
        print(f"w_degree IMPORTANCE: {w_deg_imp[0]:.2f}% (compare to PPT claim of ~21%)")
    print("=" * 60)


if __name__ == "__main__":
    main()

