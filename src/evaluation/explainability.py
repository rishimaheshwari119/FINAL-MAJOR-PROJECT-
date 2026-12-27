"""Global TreeSHAP importance, and Shapley explanations of single predictions for any model."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import FIGURE_DIR, OUTPUT_DIR, RANDOM_SEED

logger = logging.getLogger(__name__)


# Plain-language feature names in English and Hindi
FEATURE_LABELS = {
    "tfidf_review_body": ("Similarity between review texts", "रिव्यू टेक्स्ट की समानता"),
    "n_of_reviews": ("Number of reviews", "रिव्यू की संख्या"),
    "avg_review_rating": ("Average star rating", "औसत स्टार रेटिंग"),
    "avg_days_between_reviews": ("Average days between reviews", "रिव्यू के बीच औसत दिन"),
    "stdev_days_between_reviews": ("Variation in days between reviews", "रिव्यू के बीच दिनों में बदलाव"),
    "max_days_between_reviews": ("Longest gap between reviews (days)", "रिव्यू के बीच सबसे लंबा अंतराल"),
    "min_days_between_reviews": ("Shortest gap between reviews (days)", "रिव्यू के बीच सबसे छोटा अंतराल"),
    "share_helpful_reviews": ("Share of reviews marked helpful", "उपयोगी रिव्यू का अनुपात"),
    "share_1star": ("Share of 1-star reviews", "1-स्टार रिव्यू का अनुपात"),
    "share_5star": ("Share of 5-star reviews", "5-स्टार रिव्यू का अनुपात"),
    "share_photo": ("Share of reviews with photos", "फोटो वाले रिव्यू का अनुपात"),
    "std_review_len": ("Variation in review length", "रिव्यू की लंबाई में बदलाव"),
    "pagerank": ("PageRank in the shared-reviewer network", "साझा-रिव्यूअर नेटवर्क में पेजरैंक"),
    "w_degree": ("Reviewers shared with other products", "दूसरे उत्पादों के साथ साझा रिव्यूअर"),
    "clustering_coef": ("How tightly its linked products connect", "जुड़े उत्पादों की आपसी सघनता"),
    "eigenvector_cent": ("Closeness to highly connected products", "अत्यधिक जुड़े उत्पादों से निकटता"),
    **{
        f"{stat}_sim{suffix}": (f"{english} image similarity {scope}", f"{hindi} इमेज समानता {hindi_scope}")
        for stat, english, hindi in (
            ("min", "Lowest", "न्यूनतम"), ("max", "Highest", "अधिकतम"),
            ("mean", "Average", "औसत"), ("std", "Variation in", "बदलाव:"),
        )
        for suffix, scope, hindi_scope in (
            ("", "between reviews", "(रिव्यू के बीच)"),
            ("_review", "between review photos", "(रिव्यू फोटो के बीच)"),
            ("_product", "between review and seller photos", "(रिव्यू और विक्रेता फोटो के बीच)"),
        )
    },
}


def fake_class_shap_values(explainer: Any, X: pd.DataFrame) -> np.ndarray:
    """SHAP values for the fake class, shape (rows, features), whichever format the model returns."""
    values = explainer.shap_values(X)
    if isinstance(values, list):
        return values[1]
    return values[:, :, 1] if values.ndim == 3 else values


def compute_shap_explanations(
    model: Any, X: pd.DataFrame, feature_names: list[str], max_display: int = 15
) -> dict[str, Any]:
    """Compute global TreeSHAP importances; saves the summary plot and importance table."""
    explainer = shap.TreeExplainer(model)
    sv = fake_class_shap_values(explainer, X)

    # Mean absolute SHAP values per feature
    mean_abs = np.abs(sv).mean(axis=0)
    total_abs = mean_abs.sum()
    percent_importance = (mean_abs / total_abs) * 100.0 if total_abs > 0 else np.zeros_like(mean_abs)

    feature_importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
        "percent_importance": percent_importance,
    }).sort_values(by="mean_abs_shap", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(sv, X, feature_names=feature_names, show=False, max_display=max_display)
    plot_path = FIGURE_DIR / "shap_summary_plot.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP summary plot to %s", plot_path)

    csv_path = OUTPUT_DIR / "experiments" / "SHAP_FEATURE_IMPORTANCE.csv"
    feature_importance_df.to_csv(csv_path, index=False)
    logger.info("Saved SHAP feature importances to %s", csv_path)

    return {
        "explainer": explainer,
        "shap_values": sv,
        "feature_importance_df": feature_importance_df,
        "plot_path": str(plot_path),
    }


def shapley_effects(
    predict: Callable[[np.ndarray], np.ndarray], x: np.ndarray, typical: np.ndarray, n_orders: int = 200
) -> tuple[float, np.ndarray]:
    """Split predict(x) - predict(typical) between the features (Shapley values).

    Starting from a typical product, each feature is switched to this product's value, in many random
    orders, and its average effect is kept. This needs only predictions, so it works for every model.
    The effects always add up to the difference exactly. Returns predict(typical) and the effects.
    """
    d = len(x)
    orders = [np.random.default_rng(RANDOM_SEED + i).permutation(d) for i in range(n_orders // 2)]
    orders = np.array(orders + [order[::-1] for order in orders])  # reversed pairs reduce sampling noise
    switched = np.argsort(orders, axis=1)[:, None, :] < np.arange(d + 1)[None, :, None]
    p = predict(np.where(switched, x, typical).reshape(-1, d)).reshape(len(orders), d + 1)
    effects = np.empty(orders.shape)
    np.put_along_axis(effects, orders, np.diff(p, axis=1), axis=1)
    return float(p[0, 0]), effects.mean(axis=0)


def describe_effects(features: list[str], effects: np.ndarray, p: float, p_typical: float, top_k: int = 3) -> dict[str, str]:
    """Say what moved the score most, in English, Hindi and Hinglish."""
    order = np.argsort(-np.abs(effects))
    raising = [i for i in order if effects[i] >= 0.005][:top_k]
    lowering = [i for i in order if effects[i] <= -0.005][:top_k]

    def names(indices: list[int], language: int) -> str:
        return ", ".join(f"{FEATURE_LABELS[features[i]][language]} ({effects[i] * 100:+.0f})" for i in indices)

    def text(language: int, intro: str, raised: str, lowered: str) -> str:
        parts = [intro.format(p=p * 100, typical=p_typical * 100)]
        parts += [f"{raised}: {names(raising, language)}."] if raising else []
        parts += [f"{lowered}: {names(lowering, language)}."] if lowering else []
        return " ".join(parts)

    return {
        "english": text(0, "Fake score {p:.0f}%, against {typical:.0f}% for a typical product.",
                        "Raised most by (points)", "Lowered most by (points)"),
        "hindi": text(1, "फेक स्कोर {p:.0f}%, सामान्य उत्पाद का {typical:.0f}%।",
                      "स्कोर बढ़ाने वाले कारक (अंक)", "स्कोर घटाने वाले कारक (अंक)"),
        "hinglish": text(0, "Fake score {p:.0f}% hai, typical product ka {typical:.0f}% hota hai.",
                         "Score badhane wale factors (points)", "Score ghatane wale factors (points)"),
    }
