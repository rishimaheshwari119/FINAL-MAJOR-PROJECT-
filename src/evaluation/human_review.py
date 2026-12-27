"""When the model should hand a product to a person, and how much several models agree.

This is Chow's reject option (survey: Hendrickx et al., 2024, arXiv:2107.11277): scores too close
to 0.5 are not decided. The width of that band is chosen on development data only, with a safety
margin for the limited number of products (Geifman and El-Yaniv, 2017, arXiv:1705.08500).
run_human_review.py compares it with conformal prediction (Szabadváry et al., 2025, arXiv:2506.21802).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta

TARGET_ACCURACY = 0.90
CONFIDENCE = 0.90
# Five different algorithms, all using the 28 features
VOTING_MODELS = {
    "calibrated_review_network_image_xgboost": "XGBoost (calibrated)",
    "review_network_image_random_forest": "Random Forest",
    "review_network_image_catboost": "CatBoost",
    "tuned_lightgbm": "LightGBM (tuned)",
    "review_network_image_tabicl": "TabICLv2",
}


def review_mask(p: np.ndarray, half_width: float) -> np.ndarray:
    """True where a score is within `half_width` of 0.5."""
    return np.abs(np.asarray(p) - 0.5) < half_width


def score_band(y: np.ndarray, p: np.ndarray, half_width: float) -> dict[str, float]:
    """Accuracy on the products the model decides itself, and on those it hands over."""
    correct = (np.asarray(p) >= 0.5) == (np.asarray(y) == 1)
    review = review_mask(p, half_width)
    return {
        "review_share": review.mean(),
        "accuracy_all": correct.mean(),
        "accuracy_decided": correct[~review].mean(),
        "accuracy_reviewed": correct[review].mean() if review.any() else np.nan,
    }


def accuracy_lower_bound(correct: int, total: int, confidence: float = CONFIDENCE) -> float:
    """Accuracy that the true value exceeds with the given confidence (Clopper-Pearson)."""
    return float(beta.ppf(1 - confidence, correct, total - correct + 1)) if correct else 0.0


def choose_half_width(
    y: np.ndarray, p: np.ndarray, target: float = TARGET_ACCURACY, confidence: float | None = CONFIDENCE
) -> float:
    """Narrowest band whose decided products reach the target accuracy.

    With a confidence level, the lower bound of the accuracy must reach the target, not just the
    measured value, because a measured value on limited data is often too good by luck.
    """
    p = np.asarray(p)
    is_correct = (p >= 0.5) == (np.asarray(y) == 1)
    for half_width in np.arange(0, 0.5, 0.01).round(2):
        decided = is_correct[~review_mask(p, half_width)]
        if len(decided) == 0:
            break
        accuracy = decided.mean() if confidence is None else accuracy_lower_bound(decided.sum(), len(decided), confidence)
        if accuracy >= target:
            return float(half_width)
    raise ValueError(f"No review band reaches {target:.0%} accuracy.")


def vote_table(y: np.ndarray, probabilities: pd.DataFrame) -> pd.DataFrame:
    """How many products were really fake, by the number of models that called them fake."""
    votes = (probabilities >= 0.5).sum(axis=1).to_numpy()
    table = pd.DataFrame({"fake_votes": votes, "fake": np.asarray(y)}).groupby("fake_votes")["fake"]
    return table.agg(products="size", really_fake="sum").reset_index()
