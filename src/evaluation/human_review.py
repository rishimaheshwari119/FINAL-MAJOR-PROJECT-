"""When the model should hand a product to a person, and how much several models agree.

This is Chow's reject option (survey: Hendrickx et al., 2024, arXiv:2107.11277): scores too close
to 0.5 are not decided. The width of that band is chosen on development data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_ACCURACY = 0.90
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


def choose_half_width(y: np.ndarray, p: np.ndarray, target: float = TARGET_ACCURACY) -> float:
    """Narrowest band that reaches the target accuracy on the products left to the model."""
    for half_width in np.arange(0, 0.5, 0.01).round(2):
        if score_band(y, p, half_width)["accuracy_decided"] >= target:
            return float(half_width)
    raise ValueError(f"No review band reaches {target:.0%} accuracy.")


def vote_table(y: np.ndarray, probabilities: pd.DataFrame) -> pd.DataFrame:
    """How many products were really fake, by the number of models that called them fake."""
    votes = (probabilities >= 0.5).sum(axis=1).to_numpy()
    table = pd.DataFrame({"fake_votes": votes, "fake": np.asarray(y)}).groupby("fake_votes")["fake"]
    return table.agg(products="size", really_fake="sum").reset_index()
