"""Extra features about review timing.

The raw review dates are in a 1 GB file that is not included, so these are computed from the
review gap columns already in the product data.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.config import EXPERIMENT_DIR, RANDOM_SEED, REVIEW_NETWORK_FEATURES, TARGET
from src.evaluation.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

TEMPORAL_FEATURE_NAMES = [
    "review_velocity",
    "review_burstiness",
    "rating_entropy",
    "temporal_concentration",
]


def compute_temporal_proxy_features(df_product: pd.DataFrame) -> pd.DataFrame:
    """Add review speed, burstiness, rating entropy and concentration of reviews in time."""
    df = df_product.copy()

    # Reviews per day
    total_span_days = df["avg_days_between_reviews"] * (df["n_of_reviews"] - 1).clip(lower=1)
    df["review_velocity"] = df["n_of_reviews"] / total_span_days.clip(lower=1.0)

    # Burstiness: spread of the review gaps relative to their mean
    df["review_burstiness"] = df["stdev_days_between_reviews"] / df["avg_days_between_reviews"].clip(lower=0.01)

    # Entropy over 1-star, 5-star and middle ratings
    def calc_entropy(row: pd.Series) -> float:
        p1 = max(0.0, float(row["share_1star"]))
        p5 = max(0.0, float(row["share_5star"]))
        pmid = max(0.0, 1.0 - (p1 + p5))
        probs = [p1, pmid, p5]
        probs = [p for p in probs if p > 0.0]
        if not probs:
            return 0.0
        total = sum(probs)
        probs = [p / total for p in probs]
        return float(entropy(probs, base=2))

    df["rating_entropy"] = df.apply(calc_entropy, axis=1)

    # Higher when reviews come close together
    df["temporal_concentration"] = 1.0 / (df["avg_days_between_reviews"].clip(lower=0.1))

    logger.info("Computed 4 temporal features: %s", TEMPORAL_FEATURE_NAMES)
    return df


def evaluate_temporal_feature_impact(
    df_product: pd.DataFrame,
) -> Dict[str, Any]:
    """Check whether the timing features improve on review and network features."""
    df_with_temp = compute_temporal_proxy_features(df_product)

    y = df_with_temp[TARGET]
    feature_sets = {
        "Review + Network (16 features)": REVIEW_NETWORK_FEATURES,
        "Review + Network + Temporal (20 features)": REVIEW_NETWORK_FEATURES + TEMPORAL_FEATURE_NAMES,
    }
    results = []
    for features in feature_sets.values():
        split = train_test_split(df_with_temp[features], y, test_size=0.20, random_state=RANDOM_SEED, stratify=y)
        X_train, X_test, y_train, y_test = split
        scaler = StandardScaler().fit(X_train)
        model = xgb.XGBClassifier(eval_metric="logloss", random_state=RANDOM_SEED, n_estimators=100, max_depth=5)
        model.fit(scaler.transform(X_train), y_train)
        prob = model.predict_proba(scaler.transform(X_test))[:, 1]
        results.append(compute_all_metrics(y_test, (prob >= 0.5).astype(int), prob))

    df_comp = pd.DataFrame([{"feature_set": name, **m} for name, m in zip(feature_sets, results)])
    out_csv = EXPERIMENT_DIR / "TEMPORAL_FEATURE_EVALUATION.csv"
    df_comp.to_csv(out_csv, index=False)
    logger.info("Saved temporal evaluation to %s", out_csv)
    return {"comparison_df": df_comp, "metrics_base": results[0], "metrics_temp": results[1]}
