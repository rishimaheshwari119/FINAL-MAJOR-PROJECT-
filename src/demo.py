"""Small demo on made-up products: train, calibrate, score two products and explain the scores.

It needs no dataset. Usage: python src/demo.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Allow running this file directly
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.config import (
    ALL_STRUCTURED_FEATURES,
    NETWORK_FEATURES,
    REVIEW_FEATURES,
    REVIEW_NETWORK_FEATURES,
)
from src.evaluation.explainability import describe_effects, shapley_effects
from src.evaluation.risk_score import (
    compute_risk_score,
    compute_trust_adjusted_rating,
    evaluate_calibration_methods,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("demo_pipeline")


def generate_synthetic_catalog(n_samples: int = 100, seed: int = 42) -> pd.DataFrame:
    """Make up products whose fake and genuine groups differ in a realistic direction."""
    rng = np.random.RandomState(seed)
    product_ids = [1000 + i for i in range(n_samples)]
    labels = rng.binomial(1, 0.42, size=n_samples)

    data: Dict[str, Any] = {
        "product_ID": product_ids,
        "fake": labels,
    }

    # 12 review features
    data["tfidf_review_body"] = rng.uniform(0.1, 0.9, size=n_samples)
    data["n_of_reviews"] = rng.exponential(scale=50, size=n_samples) + 5
    data["avg_review_rating"] = np.where(
        labels == 1,
        rng.uniform(4.3, 5.0, size=n_samples),
        rng.uniform(2.5, 4.5, size=n_samples),
    )
    data["avg_days_between_reviews"] = rng.exponential(scale=3.0, size=n_samples) + 0.1
    data["stdev_days_between_reviews"] = rng.uniform(0.5, 10.0, size=n_samples)
    data["max_days_between_reviews"] = data["avg_days_between_reviews"] * rng.uniform(2.0, 5.0, size=n_samples)
    data["min_days_between_reviews"] = rng.uniform(0.0, 0.5, size=n_samples)
    data["share_helpful_reviews"] = rng.uniform(0.0, 0.8, size=n_samples)
    data["share_1star"] = np.where(labels == 1, rng.uniform(0.0, 0.05, size=n_samples), rng.uniform(0.05, 0.35, size=n_samples))
    data["share_5star"] = np.where(labels == 1, rng.uniform(0.70, 0.99, size=n_samples), rng.uniform(0.20, 0.65, size=n_samples))
    data["share_photo"] = rng.uniform(0.0, 0.4, size=n_samples)
    data["std_review_len"] = rng.uniform(10.0, 120.0, size=n_samples)

    # 4 network features
    data["pagerank"] = np.where(labels == 1, rng.uniform(0.0004, 0.002, size=n_samples), rng.uniform(0.00005, 0.0003, size=n_samples))
    data["w_degree"] = np.where(labels == 1, rng.uniform(20.0, 80.0, size=n_samples), rng.uniform(1.0, 15.0, size=n_samples))
    data["clustering_coef"] = np.where(labels == 1, rng.uniform(0.35, 0.85, size=n_samples), rng.uniform(0.0, 0.25, size=n_samples))
    data["eigenvector_cent"] = np.where(labels == 1, rng.uniform(0.05, 0.25, size=n_samples), rng.uniform(0.001, 0.04, size=n_samples))

    # 12 image features
    for col in [
        "min_sim", "max_sim", "mean_sim", "std_sim",
        "min_sim_review", "max_sim_review", "mean_sim_review", "std_sim_review",
        "min_sim_product", "max_sim_product", "mean_sim_product", "std_sim_product",
    ]:
        data[col] = rng.uniform(0.1, 0.95, size=n_samples)

    return pd.DataFrame(data)


def run_demo() -> Dict[str, Any]:
    print("Fake review detection demo")

    print("\nMaking up a small product catalog...")
    df = generate_synthetic_catalog(n_samples=120, seed=42)
    print(f"  {len(df)} products, {int(df['fake'].sum())} of them fake")

    print("\nChecking the features...")
    features = REVIEW_NETWORK_FEATURES
    missing = [f for f in features if f not in df.columns]
    assert not missing, f"Missing features: {missing}"
    print(f"  {len(features)} features present (12 review, 4 network)")

    print("\nTraining and calibrating the model...")
    dev_mask = np.arange(len(df)) < 80
    df_dev, df_test = df[dev_mask], df[~dev_mask]

    X_dev = df_dev[features].values
    y_dev = df_dev["fake"].values
    X_test = df_test[features].values
    y_test = df_test["fake"].values

    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=30, max_depth=4, random_state=42)),
    ])

    cal_results, calibrated_model = evaluate_calibration_methods(
        base_pipeline, X_dev, y_dev, X_test, y_test, output_path=None
    )
    print(f"  Chosen calibration: {cal_results['best_method']}")

    print("\nScoring one fake and one genuine product...")
    case_a = df_test[df_test["fake"] == 1].iloc[0]
    case_b = df_test[df_test["fake"] == 0].iloc[0]

    demo_products = [
        ("Fake product", case_a),
        ("Genuine product", case_b),
    ]

    simulated_responses = []

    for label, row in demo_products:
        input_df = pd.DataFrame([row[features].to_dict()])[features]
        input_vals = input_df.values
        p_fake = float(calibrated_model.predict_proba(input_vals)[0, 1])

        risk_score, risk_tier = compute_risk_score(p_fake)

        displayed_rating = float(row["avg_review_rating"])
        adjusted_rating = compute_trust_adjusted_rating(displayed_rating, p_fake)

        # Same explanation function as the API
        p_typical, effects = shapley_effects(
            lambda rows: calibrated_model.predict_proba(rows)[:, 1], input_vals[0], np.median(X_dev, axis=0), n_orders=20
        )
        explanation = describe_effects(features, effects, p_fake, p_typical)

        api_payload = {
            "product_ID": int(row["product_ID"]),
            "model_name": "review_network_random_forest",
            "p_fake": round(p_fake, 4),
            "is_fake_prediction": bool(p_fake >= 0.5),
            "risk_score": risk_score,
            "risk_tier": risk_tier,
            "displayed_rating": round(displayed_rating, 2),
            "trust_adjusted_rating": adjusted_rating,
            "explanation_english": explanation["english"],
            "explanation_hindi": explanation["hindi"],
            "explanation_hinglish": explanation["hinglish"],
        }
        simulated_responses.append(api_payload)

        print(f"\n--- {label} (ID {api_payload['product_ID']}) ---")
        print(f"  Star rating            : {displayed_rating:.2f} ★")
        print(f"  Probability of fake    : {p_fake:.4f} ({p_fake * 100:.1f}%)")
        print(f"  Risk score             : {risk_score:.1f} / 100 ({risk_tier})")
        print(f"  Adjusted rating        : {adjusted_rating:.2f} ★")
        print(f"  Explanation (EN)       : {explanation['english']}")
        print(f"  Explanation (HI)       : {explanation['hindi']}")
        print(f"  Explanation (Hinglish) : {explanation['hinglish']}")

    print("\nThe API would answer:")
    print(json.dumps(simulated_responses[0], indent=2, ensure_ascii=False))

    return {"status": "success", "responses": simulated_responses}


if __name__ == "__main__":
    run_demo()
