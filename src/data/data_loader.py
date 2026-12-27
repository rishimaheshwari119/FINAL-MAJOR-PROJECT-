"""Load and check the datasets."""

from __future__ import annotations

import gzip
import json
import logging
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RANDOM_SEED,
    TEST_SIZE,
    DATA_TEXT,
    DATA_UCSD,
    DATA_WITH_IMG,
    DATA_WITHOUT_IMG,
    ID_COL,
    RAW_PRODUCTS,
    RAW_REVIEWS,
    TARGET,
    REVIEW_FEATURES,
    NETWORK_FEATURES,
    IMAGE_FEATURES,
)

logger = logging.getLogger(__name__)


def load_product_data(with_images: bool = True) -> pd.DataFrame:
    """Load the labelled products: 3,327 rows with image features, or 3,408 rows without them."""
    path = DATA_WITH_IMG if with_images else DATA_WITHOUT_IMG
    logger.info("Loading product data from %s", path.name)
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].astype(int)
    logger.info(
        "Loaded %d rows, %d columns.  Positive-class rate: %.2f%%",
        len(df),
        len(df.columns),
        df[TARGET].mean() * 100,
    )
    return df


def split_dev_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the project's fixed stratified 80% development / 20% holdout split."""
    return train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=df[TARGET]
    )


def load_text_data() -> pd.DataFrame:
    """Load the 1,000 TF-IDF text columns for the 3,327 labelled products."""
    logger.info("Loading text features from %s", DATA_TEXT.name)
    df = pd.read_csv(DATA_TEXT)
    df[TARGET] = df[TARGET].astype(int)
    logger.info("Loaded text data: %d rows, %d columns.", len(df), len(df.columns))
    return df


def load_ucsd_data() -> pd.DataFrame:
    """Load the 64,585 UCSD products, which have no `fake` label."""
    logger.info("Loading UCSD data from %s", DATA_UCSD.name)
    df = pd.read_csv(DATA_UCSD)
    logger.info("Loaded UCSD data: %d rows, %d columns.", len(df), len(df.columns))
    return df


def load_raw_reviews() -> pd.DataFrame:
    """Load the 701,528 Amazon All Beauty reviews (2000-2023) with reviewer IDs. DATASET_SETUP.md says where to get them."""
    def read(path, fields: dict[str, str]) -> pd.DataFrame:
        with gzip.open(path, "rt") as lines:
            rows = [[row.get(name) for name in fields] for row in map(json.loads, lines)]
        return pd.DataFrame(rows, columns=list(fields.values()))

    reviews = read(RAW_REVIEWS, {
        "user_id": "reviewer", "parent_asin": "product", "rating": "rating", "timestamp": "day",
        "verified_purchase": "verified", "helpful_vote": "helpful", "text": "text",
    })
    reviews["day"] /= 86_400_000  # milliseconds to days
    products = read(RAW_PRODUCTS, {"parent_asin": "product", "store": "brand"})
    return reviews.merge(products, on="product", how="left").sort_values("day", ignore_index=True)


def validate_data(
    df: pd.DataFrame,
    *,
    expected_target: str = TARGET,
    expected_id: str = ID_COL,
    required_features: list[str] | None = None,
) -> dict[str, Any]:
    """Check the target, IDs, empty columns and required features.

    Returns {"passed": bool, "issues": list of problems}. Missing values are only logged.
    """
    issues: list[str] = []

    if expected_target not in df.columns:
        issues.append(f"Target column '{expected_target}' not found.")
    else:
        unique_vals = set(df[expected_target].dropna().unique())
        if not unique_vals.issubset({0, 1}):
            issues.append(
                f"Target has unexpected values: {unique_vals - {0, 1}}"
            )

    if expected_id not in df.columns:
        issues.append(f"ID column '{expected_id}' not found.")
    else:
        n_dup = df[expected_id].duplicated().sum()
        if n_dup > 0:
            issues.append(f"{n_dup} duplicate product IDs found.")

    null_cols = [c for c in df.columns if df[c].isna().all()]
    if null_cols:
        issues.append(f"Fully-null columns: {null_cols}")

    # Missing values (warn, don't fail)
    n_missing = df.isna().sum().sum()
    if n_missing > 0:
        issues.append(f"{n_missing} total missing values across all columns.")

    # Required features
    if required_features is not None:
        missing_feats = [f for f in required_features if f not in df.columns]
        if missing_feats:
            issues.append(f"Missing required features: {missing_feats}")

    passed = len(issues) == 0
    if passed:
        logger.info("Data validation PASSED.")
    else:
        for iss in issues:
            logger.warning("Validation issue: %s", iss)

    return {"passed": passed, "issues": issues}


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return the size, missing values, class counts and basic statistics of a dataset."""
    summary: dict[str, Any] = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "n_missing": int(df.isna().sum().sum()),
        "columns": list(df.columns),
    }

    if TARGET in df.columns:
        vc = df[TARGET].value_counts().to_dict()
        summary["target_distribution"] = vc
        summary["positive_rate"] = float(df[TARGET].mean())

    # Which feature groups are present?
    groups_present: dict[str, bool] = {}
    for name, feats in [
        ("review", REVIEW_FEATURES),
        ("network", NETWORK_FEATURES),
        ("image", IMAGE_FEATURES),
    ]:
        groups_present[name] = all(f in df.columns for f in feats)
    summary["feature_groups_present"] = groups_present

    summary["numeric_stats"] = (
        df.select_dtypes("number").describe().to_dict()
    )

    return summary
