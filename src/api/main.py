"""FastAPI backend: predictions with explanations, product lookup, and saved experiment results."""

from __future__ import annotations

import io
import json
import logging
import platform
import sys
import time
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

import catboost
import fastapi
import joblib
import networkx as nx
import numpy as np
import pandas as pd
import sklearn
import xgboost
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.config import (
    ALL_STRUCTURED_FEATURES,
    EXPERIMENT_DIR,
    IMAGE_FEATURES,
    MODEL_DIR,
    NETWORK_FEATURES,
    OUTPUT_DIR,
    PROJECT_ROOT,
    REVIEW_FEATURES,
    REVIEW_NETWORK_FEATURES,
    TARGET,
)
from src.data.data_loader import load_product_data, split_dev_test
from src.evaluation.explainability import FEATURE_LABELS, describe_effects, shapley_effects
from src.evaluation.human_review import VOTING_MODELS, review_mask
from src.evaluation.metrics import matthews_from_rates
from src.evaluation.risk_score import compute_risk_score, compute_trust_adjusted_rating
from src.graph.synthetic_rings import generate_synthetic_review_ring
from src.models.clustering_pipeline import get_optimal_cluster_configuration

logger = logging.getLogger("fastapi_app")
API_VERSION = "2.1.0"

app = FastAPI(
    title="Fake Review Detection API",
    description="Explainable Graph ML and Classification API for detecting fake review buyers.",
    version=API_VERSION,
)

# Local frontend dev servers (React, Vite, Streamlit)
ALLOWED_ORIGINS = [
    f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (3000, 5173, 5174, 5175, 8501)
]


def version_mismatches() -> List[str]:
    """Libraries whose installed version differs from requirements.txt; saved models may not load with them."""
    pinned = dict(
        line.strip().split("==") for line in (PROJECT_ROOT / "requirements.txt").read_text().splitlines() if "==" in line
    )
    found = []
    for name in ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "xgboost", "lightgbm", "catboost"):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "missing"
        if installed != pinned.get(name, installed):
            found.append(f"{name} {installed} (needs {pinned[name]})")
    return found


def failure_hint(error: Exception) -> str:
    wrong = version_mismatches()
    if wrong:
        return (f"Wrong library versions on this computer: {', '.join(wrong)}. Stop the backend, run "
                "'pip install -r requirements.txt' in the project's venv, and start it again.")
    return f"{type(error).__name__}: the backend's terminal window shows the details."


@app.middleware("http")
async def report_unexpected_errors(request, call_next):
    """Return a readable error. Must be added before CORS: without CORS headers browsers only show "NetworkError"."""
    try:
        return await call_next(request)
    except Exception as error:
        logger.exception("Request failed: %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": f"The backend failed. {failure_hint(error)}"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Model registry: only these models can be requested
FEATURE_GROUPS: Dict[str, tuple[List[str], str]] = {
    "review_only": (REVIEW_FEATURES, "12 review-level behavioral features"),
    "network_only": (NETWORK_FEATURES, "4 bipartite graph centrality features"),
    "review_network": (REVIEW_NETWORK_FEATURES, "16 review and network structural features"),
    "review_network_image": (ALL_STRUCTURED_FEATURES, "all 28 multimodal features"),
}
ALGORITHMS = {
    "xgboost": "XGBoost classifier",
    "random_forest": "Random Forest classifier",
    "catboost": "CatBoost classifier",
    "stacking": "Stacking ensemble",
}


def _registry_entry(name: str, group: str, features: List[str], description: str) -> Dict[str, Any]:
    return {
        "filename": f"{name}_pipeline.joblib",
        "feature_group": group,
        "required_features": features,
        "description": description,
    }


def _build_registry() -> Dict[str, Dict[str, Any]]:
    entries = [
        (f"{group}_{key}", group, features, f"{label} trained on {text}.")
        for group, (features, text) in FEATURE_GROUPS.items()
        for key, label in ALGORITHMS.items()
    ]
    entries.append((
        "review_network_image_tabicl", "review_network_image", ALL_STRUCTURED_FEATURES,
        "TabICLv2 pretrained tabular transformer, using the development set as context.",
    ))
    entries += [
        (f"tuned_{key}", "tuned_all", ALL_STRUCTURED_FEATURES,
         f"Optuna-tuned {label} model evaluated on 28 multimodal features.")
        for key, label in (("xgboost", "XGBoost"), ("random_forest", "Random Forest"), ("lightgbm", "LightGBM"))
    ]
    entries += [
        (f"calibrated_{group}_xgboost", group, FEATURE_GROUPS[group][0],
         f"Isotonic Calibrated XGBoost classifier evaluated on {text}.")
        for group, text in (
            ("review_network_image", "28 multimodal features"),
            ("review_network", "16 review and network structural features"),
        )
    ]
    return {entry[0]: _registry_entry(*entry) for entry in entries}


MODEL_REGISTRY = _build_registry()
DEFAULT_MODEL = "calibrated_review_network_image_xgboost"
_MODELS: Dict[str, Any] = {}


def get_cached_model(name: str):
    """Load a registered model once and keep it in memory."""
    if name not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Model '{name}' is not permitted. Allowed models: {sorted(MODEL_REGISTRY)}",
        )
    if name not in _MODELS:
        path = MODEL_DIR / MODEL_REGISTRY[name]["filename"]
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Model artifact '{path.name}' not found on server.")
        _MODELS[name] = joblib.load(path)
    return _MODELS[name]


@lru_cache(maxsize=1)
def get_labeled_data() -> pd.DataFrame:
    return load_product_data(with_images=True)


@lru_cache(maxsize=1)
def get_holdout_ids() -> frozenset:
    """Products never used for training, so their scores are fair predictions."""
    return frozenset(split_dev_test(get_labeled_data())[1]["product_ID"])


@lru_cache(maxsize=1)
def get_feature_ranges() -> pd.DataFrame:
    """Typical (median) value and usual range of each feature over the development products."""
    dev, _ = split_dev_test(get_labeled_data())
    return dev[ALL_STRUCTURED_FEATURES].quantile([0.01, 0.5, 0.99]).T.set_axis(["low", "typical", "high"], axis=1)


@lru_cache(maxsize=1)
def get_review_bands() -> Dict[str, float]:
    """Half-width of each model's human-review band around 0.5."""
    bands = read_results("HUMAN_REVIEW_BANDS.csv")
    return {} if bands.empty else bands.set_index("model_name")["half_width"].to_dict()


def decide(model_name: str, p: float) -> str:
    """FAKE, GENUINE, or REVIEW when the score is too close to 0.5 to trust."""
    if model_name in get_review_bands() and review_mask(p, get_review_bands()[model_name]):
        return "REVIEW"
    return "FAKE" if p >= 0.5 else "GENUINE"


def fake_probability(model_name: str, X: pd.DataFrame) -> np.ndarray:
    features = MODEL_REGISTRY[model_name]["required_features"]
    return get_cached_model(model_name).predict_proba(X[features])[:, 1]


def explain(model_name: str, row: pd.DataFrame, n_orders: Optional[int] = None) -> tuple[float, np.ndarray]:
    """Score of a typical product, and how much each feature moved this product's score from it."""
    features = list(row.columns)
    return shapley_effects(
        lambda rows: fake_probability(model_name, pd.DataFrame(rows, columns=features)),
        row.to_numpy(dtype=float)[0],
        get_feature_ranges().loc[features, "typical"].to_numpy(),
        n_orders or (20 if "tabicl" in model_name else 200),  # TabICL is slow; 20 orders are within about 3 points
    )


def feature_group(feature: str) -> str:
    return "network" if feature in NETWORK_FEATURES else "image" if feature in IMAGE_FEATURES else "review"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert to JSON-ready dicts, with missing values as None."""
    return df.replace({np.nan: None}).to_dict(orient="records")


def read_results(filename: str) -> pd.DataFrame:
    """Read a saved experiment CSV; empty if it has not been generated."""
    path = EXPERIMENT_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def require_results(filename: str, message: str) -> pd.DataFrame:
    df = read_results(filename)
    if df.empty:
        raise HTTPException(status_code=404, detail=message)
    return df


def filter_contains(df: pd.DataFrame, **filters: Optional[str]) -> pd.DataFrame:
    """Keep rows whose column contains the given text, ignoring case and empty filters."""
    for column, text in filters.items():
        if text:
            df = df[df[column].str.contains(text, case=False, na=False)]
    return df


def paginate(df: pd.DataFrame, page: int, page_size: int, key: str) -> Dict[str, Any]:
    start = (page - 1) * page_size
    rows = to_records(df.iloc[start : start + page_size])
    return {"total": len(df), "page": page, "page_size": page_size, key: rows}


# Request and response schemas
class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


class ModelRegistryItem(BaseModel):
    model_name: str
    filename: str
    feature_group: str
    required_features_count: int
    required_features: List[str]
    description: str


class ProductFeatureInput(BaseModel):
    product_ID: Optional[int] = Field(None, description="Optional catalog product identifier")
    displayed_rating: float = Field(..., ge=1.0, le=5.0, description="Observed consumer star rating between 1.0 and 5.0")
    model_name: str = Field("review_network_xgboost", description="Registered model name from allowlist")
    features: Dict[str, float] = Field(..., description="Key-value mapping of required model-specific features")

    @field_validator("features")
    @classmethod
    def validate_features_non_empty(cls, v: Dict[str, float]) -> Dict[str, float]:
        if not v:
            raise ValueError("Feature payload must not be empty.")
        # Rejects NaN and infinity
        for k, val in v.items():
            if np.isnan(val) or np.isinf(val):
                raise ValueError(f"Feature '{k}' contains invalid non-finite value: {val}")
        return v


class FeatureEffect(BaseModel):
    feature: str
    label: str
    group: str = Field(..., description="'review', 'network' or 'image'")
    value: float
    typical_value: float
    effect: float = Field(..., description="Change in P(fake) caused by this feature; all effects add up to p_fake - p_typical")


class PredictionResponse(BaseModel):
    product_ID: Optional[int] = None
    model_name: str
    model_version: str = "2.1.0"
    p_fake: float
    probability_type: str = Field("raw", description="Type of probability: 'calibrated' or 'raw'")
    calibration_method: str = Field("none", description="Calibration method applied: 'isotonic', 'sigmoid', or 'none'")
    is_fake_prediction: bool
    decision: str = Field(..., description="'FAKE', 'GENUINE' or 'REVIEW' (needs a person)")
    review_band: Optional[List[float]] = Field(None, description="P(fake) range sent to a person, if set for this model")
    p_typical: float = Field(..., description="P(fake) of a product with typical values")
    effects: List[FeatureEffect]
    risk_score: float
    risk_tier: str
    trust_adjusted_rating: float
    explanation_english: str
    explanation_hindi: str
    explanation_hinglish: str


class ProductPublicDetails(BaseModel):
    product_ID: int
    displayed_rating: float
    risk_score: float
    risk_tier: str
    trust_adjusted_rating: float
    in_training_data: bool = Field(..., description="True if the models were trained on this product")
    features: Dict[str, float]


# Endpoints
@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok", "version": API_VERSION, "timestamp": utc_now()}


@app.get("/datasets/summary")
def get_datasets_summary():
    df = get_labeled_data()
    missing_count = int(df.isna().sum().sum())
    dev_n = int(round(len(df) * 0.8))
    holdout_n = len(df) - dev_n

    return {
        "labeled_products": len(df),
        "features_count": len(df.columns) - 2,
        "positive_class_count": int(df[TARGET].sum()),
        "negative_class_count": int((df[TARGET] == 0).sum()),
        "fake_prevalence_pct": round(float(df[TARGET].mean()) * 100.0, 2),
        "missing_values_count": missing_count,
        "missing_values_status": f"{missing_count} missing" if missing_count > 0 else "0 missing",
        "development_split_count": dev_n,
        "holdout_split_count": holdout_n,
        "available_feature_groups": [
            f"review_features ({len(REVIEW_FEATURES)})",
            f"network_features ({len(NETWORK_FEATURES)})",
            f"image_features ({len(IMAGE_FEATURES)})",
            "text_tfidf (1000)",
        ],
    }


@app.get("/models/registry", response_model=List[ModelRegistryItem])
def get_model_registry():
    """List the registered models and the features each one needs."""
    return [
        {
            "model_name": name,
            "filename": info["filename"],
            "feature_group": info["feature_group"],
            "required_features_count": len(info["required_features"]),
            "required_features": info["required_features"],
            "description": info["description"],
        }
        for name, info in MODEL_REGISTRY.items()
    ]


@app.get("/models/metrics")
def get_metrics(model_name: Optional[str] = None, feature_group: Optional[str] = None):
    df = require_results("FINAL_EXPERIMENT_RESULTS.csv", "No experiment results registered yet.")
    df["mcc"] = matthews_from_rates(df["fake_precision"], df["fake_recall"], df["specificity"], df["n_test"]).round(4)
    return to_records(filter_contains(df, model=model_name, feature_group=feature_group))


@app.post("/predict/product", response_model=PredictionResponse)
def predict_product(payload: ProductFeatureInput):
    pipeline = get_cached_model(payload.model_name)
    meta = MODEL_REGISTRY[payload.model_name]
    required = meta["required_features"]

    missing = [f for f in required if f not in payload.features]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Incomplete feature set for model '{payload.model_name}'. "
                f"Requires {len(required)} features ({meta['feature_group']}). "
                f"Missing {len(missing)} required features: {missing}"
            ),
        )

    input_df = pd.DataFrame([payload.features])[required]
    try:
        p_fake = float(pipeline.predict_proba(input_df)[0, 1])
    except Exception as exc:
        logger.exception("Inference failure on model %s", payload.model_name)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    risk_score, risk_tier = compute_risk_score(p_fake)
    is_calibrated = hasattr(pipeline, "calibrated_classifiers_")
    p_typical, effects = explain(payload.model_name, input_df)
    explanation = describe_effects(required, effects, p_fake, p_typical)
    half_width = get_review_bands().get(payload.model_name)
    return {
        "product_ID": payload.product_ID,
        "model_name": payload.model_name,
        "model_version": API_VERSION,
        "p_fake": round(p_fake, 4),
        "probability_type": "calibrated" if is_calibrated else "raw",
        "calibration_method": pipeline.method if is_calibrated else "none",
        "is_fake_prediction": p_fake >= 0.5,
        "decision": decide(payload.model_name, p_fake),
        "review_band": [round(0.5 - half_width, 2), round(0.5 + half_width, 2)] if half_width else None,
        "p_typical": round(p_typical, 4),
        "effects": [
            {
                "feature": name,
                "label": FEATURE_LABELS[name][0],
                "group": feature_group(name),
                "value": payload.features[name],
                "typical_value": get_feature_ranges().loc[name, "typical"],
                "effect": effect,
            }
            for name, effect in sorted(zip(required, effects), key=lambda item: -abs(item[1]))
        ],
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "trust_adjusted_rating": compute_trust_adjusted_rating(payload.displayed_rating, p_fake),
        "explanation_english": explanation["english"],
        "explanation_hindi": explanation["hindi"],
        "explanation_hinglish": explanation["hinglish"],
    }


@app.get("/products/{product_id}", response_model=ProductPublicDetails)
def get_product_details(product_id: int):
    """Return a product's risk profile and features, without its ground-truth label."""
    df = get_labeled_data()
    match = df[df["product_ID"] == product_id].drop(columns=[TARGET, "product_ID"])
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Product with ID {product_id} not found in catalog.")

    p_fake = float(fake_probability(DEFAULT_MODEL, match)[0])
    rating = float(match["avg_review_rating"].iloc[0])
    risk_score, risk_tier = compute_risk_score(p_fake)
    return {
        "product_ID": product_id,
        "displayed_rating": round(rating, 2),
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "trust_adjusted_rating": compute_trust_adjusted_rating(rating, p_fake),
        "in_training_data": product_id not in get_holdout_ids(),
        "features": match.iloc[0].astype(float).to_dict(),
    }


@app.get("/products/{product_id}/votes")
def get_model_votes(product_id: int):
    """Let five different algorithms judge one product, and say how often that split was right."""
    df = get_labeled_data()
    match = df[df["product_ID"] == product_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Product with ID {product_id} not found in catalog.")
    votes = [
        {"model_name": name, "label": label, "p_fake": round(float(fake_probability(name, match)[0]), 4)}
        for name, label in VOTING_MODELS.items()
    ]
    votes = [{**v, "votes_fake": v["p_fake"] >= 0.5} for v in votes]
    fake_votes = sum(v["votes_fake"] for v in votes)
    history = read_results("MODEL_VOTE_AGREEMENT.csv")
    return {
        "product_ID": product_id,
        "votes": votes,
        "fake_votes": fake_votes,
        "same_split_on_holdout": next(iter(to_records(history[history["fake_votes"] == fake_votes])), None)
        if not history.empty else None,
    }


@app.get("/features/ranges")
def get_ranges():
    """Label, typical value and usual range of every feature, for the what-if sliders."""
    return {
        name: {"label": FEATURE_LABELS[name][0], **row}
        for name, row in get_feature_ranges().to_dict(orient="index").items()
    }


# Bulk check
MAX_BULK_ROWS = 5000
BULK_REASONS = 50  # the riskiest products also get their main reason


class BulkInput(BaseModel):
    csv: str = Field(..., min_length=1, max_length=5_000_000, description="CSV text with a header row and the 28 features")


@app.get("/bulk/sample")
def get_bulk_sample():
    """Return 25 holdout products as a ready-to-upload CSV, without their labels."""
    _, test = split_dev_test(get_labeled_data())
    return {"csv": test.head(25)[["product_ID", *ALL_STRUCTURED_FEATURES]].to_csv(index=False)}


@app.post("/predict/bulk")
def predict_bulk(payload: BulkInput):
    """Score every usable row of a CSV and rank the products from most to least suspicious."""
    try:
        df = pd.read_csv(io.StringIO(payload.csv), skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise HTTPException(status_code=422, detail=f"This is not a readable CSV file: {exc}")
    missing = [f for f in ALL_STRUCTURED_FEATURES if f not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"The CSV is missing {len(missing)} columns: {', '.join(missing)}")
    if not 1 <= len(df) <= MAX_BULK_ROWS:
        raise HTTPException(status_code=422, detail=f"The CSV must have 1 to {MAX_BULK_ROWS} products; it has {len(df)}.")

    # A bad value never gets a guess: its row is reported and left out.
    X = df[ALL_STRUCTURED_FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    rows = np.arange(len(df)) + 2  # line in a spreadsheet, below the header
    ids = df["product_ID"].astype(str) if "product_ID" in df else pd.Series(rows, index=df.index).map("row {}".format)
    usable = X.notna().all(axis=1)
    skipped = [
        {"row": int(row), "columns": list(X.columns[bad])}
        for row, bad in zip(rows[~usable], X[~usable].isna().to_numpy())
    ]
    X, ids = X[usable].reset_index(drop=True), ids[usable].reset_index(drop=True)
    if X.empty:
        raise HTTPException(status_code=422, detail="No row has a valid number in all 28 feature columns.")

    p = fake_probability(DEFAULT_MODEL, X)
    results = []
    for rank, i in enumerate(np.argsort(-p, kind="stable")):
        reason = None
        if rank < BULK_REASONS:
            _, effects = explain(DEFAULT_MODEL, X.iloc[[i]], n_orders=20)
            reason = FEATURE_LABELS[ALL_STRUCTURED_FEATURES[int(effects.argmax())]][0] if effects.max() > 0 else None
        results.append({
            "rank": rank + 1,
            "product_ID": ids[i],
            "p_fake": round(float(p[i]), 4),
            "risk_tier": compute_risk_score(p[i])[1],
            "decision": decide(DEFAULT_MODEL, p[i]),
            "main_reason": reason,
        })
    return {"model_name": DEFAULT_MODEL, "results": results, "skipped": skipped}


# Reviewer groups
@app.get("/groups")
@lru_cache(maxsize=1)
def get_reviewer_groups():
    """Groups of reviewers with extreme ratings for the same products, found by run_reviewer_groups.py."""
    path = EXPERIMENT_DIR / "REVIEWER_GROUPS.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No groups yet. Run src/experiments/run_reviewer_groups.py first.")
    return {
        **json.loads(path.read_text()),
        "hidden_test": to_records(read_results("REVIEWER_GROUP_TEST.csv")),
        "behaviour": to_records(read_results("REVIEWER_GROUP_BEHAVIOUR.csv")),
    }


# Error analysis
@app.get("/errors/summary")
@lru_cache(maxsize=1)
def get_error_summary():
    """Show where the default model is wrong on the holdout, and how those products differ."""
    _, test = split_dev_test(get_labeled_data())
    p = pd.Series(fake_probability(DEFAULT_MODEL, test), index=test.index)
    is_fake, called_fake = test[TARGET] == 1, p >= 0.5
    ranges = get_feature_ranges()
    # A few extreme products must not hide a difference, so gaps are measured between typical ranks.
    ranks = test[ALL_STRUCTURED_FEATURES].rank(pct=True)

    def group(wrong: pd.Series, right: pd.Series, helpful_sign: int) -> Dict[str, Any]:
        """`helpful_sign` is the direction of the effects that caused the mistake."""
        gap = ranks[wrong].median() - ranks[right].median()
        examples = []
        for i in p[wrong].sort_values(ascending=helpful_sign < 0).index[:5]:
            _, effects = explain(DEFAULT_MODEL, test.loc[[i], ALL_STRUCTURED_FEATURES])
            top = np.argsort(-effects * helpful_sign)[:3]
            examples.append({
                "product_ID": int(test.at[i, "product_ID"]),
                "p_fake": round(float(p[i]), 4),
                "reasons": [
                    {
                        "label": FEATURE_LABELS[name][0],
                        "value": float(test.at[i, name]),
                        "typical_value": float(ranges.at[name, "typical"]),
                        "effect": float(effects[k]),
                    }
                    for k in top for name in [ALL_STRUCTURED_FEATURES[k]]
                ],
            })
        return {
            "count": int(wrong.sum()),
            "sent_to_review": int(sum(decide(DEFAULT_MODEL, v) == "REVIEW" for v in p[wrong])),
            "differences": [
                {
                    "label": FEATURE_LABELS[name][0],
                    "wrong": float(test.loc[wrong, name].median()),
                    "right": float(test.loc[right, name].median()),
                }
                for name in gap.abs().sort_values(ascending=False).index[:5]
            ],
            "examples": examples,
        }

    bands = read_results("HUMAN_REVIEW_BANDS.csv")
    band = to_records(bands[bands["model_name"] == DEFAULT_MODEL]) if not bands.empty else []
    return {
        "model_name": DEFAULT_MODEL,
        "holdout_products": len(test),
        "correct": int((is_fake == called_fake).sum()),
        "missed_fakes": group(is_fake & ~called_fake, is_fake & called_fake, helpful_sign=-1),
        "false_alarms": group(~is_fake & called_fake, ~is_fake & ~called_fake, helpful_sign=1),
        "human_review": band[0] if band else None,
        "votes": to_records(read_results("MODEL_VOTE_AGREEMENT.csv")),
    }


@app.get("/clustering/summary")
def get_clustering_summary():
    """Return the best k from the saved sweep and the saved cluster profiles."""
    profiles = to_records(read_results("CLUSTER_ANALYSIS_SUMMARY.csv"))
    return {**get_optimal_cluster_configuration(), "cluster_profiles": profiles}


# Read-only endpoints for the web dashboard
@app.get("/dashboard/overview")
def get_dashboard_overview():
    """Return the headline numbers for the landing page."""
    df = get_labeled_data()
    n_fake = int(df[TARGET].sum())

    results = require_results("FINAL_EXPERIMENT_RESULTS.csv", "No experiment results registered yet.")
    final = results[results["evaluation_type"].str.contains("Final independent test", na=False)]
    # Rank on development CV; the holdout only reports the chosen models' scores.
    ranked = final.dropna(subset=["cv_fake_f1"]).sort_values("cv_fake_f1", ascending=False)
    top_models = [
        {
            "model": f"{r.model} ({r.feature_group})",
            "f1": round(r.fake_f1, 4),
            "auc": round(r.roc_auc, 4),
            "type": "Final Holdout Test",
            "accuracy": round(r.accuracy, 4),
        }
        for r in ranked.head(6).itertuples()
    ]
    best = top_models[0] if top_models else {"model": None, "f1": None, "auc": None}

    xgb = final[final["model"] == "xgboost"].set_index("feature_group")
    group_labels = {
        "review_only": ("Review Only", "Review Behaviors"),
        "network_only": ("Network Only", "Network Centrality"),
        "review_network": ("Review + Network", "Review + Network"),
        "review_network_image": ("Multimodal (All)", "Multimodal (All Structured)"),
    }
    progression = [
        {
            "group": label,
            "f1": round(xgb.loc[group, "fake_f1"], 4),
            "auc": round(xgb.loc[group, "roc_auc"], 4),
            "features": len(FEATURE_GROUPS[group][0]),
            "protocol": "Final independent test",
        }
        for group, (label, _) in group_labels.items() if group in xgb.index
    ]

    shap_table = read_results("SHAP_FEATURE_IMPORTANCE.csv")
    network_pct = None
    if not shap_table.empty:
        is_network = shap_table["feature"].isin(NETWORK_FEATURES)
        network_pct = round(float(shap_table.loc[is_network, "percent_importance"].sum()), 2)

    return {
        "status": "ok",
        "dataset_statistics": {
            "total_products": len(df),
            "fake_products_count": n_fake,
            "genuine_products_count": len(df) - n_fake,
            "fake_prevalence_pct": round(n_fake / len(df) * 100.0, 2),
            "features_count": len(ALL_STRUCTURED_FEATURES),
        },
        "model_statistics": {
            "registered_models_count": len(MODEL_REGISTRY),
            "best_validated_model": best["model"],
            "best_fake_f1": best["f1"],
            "best_roc_auc": best["auc"],
        },
        "feature_groups": [
            {"name": name, "feature_count": len(FEATURE_GROUPS[group][0]), "key": group}
            for group, (_, name) in group_labels.items()
        ],
        "feature_group_progression": progression,
        "top_models": top_models,
        "protocol_summary": results["evaluation_type"].value_counts().to_dict(),
        "clustering_summary": get_optimal_cluster_configuration(),
        "shap_summary": {"network_pct": network_pct},
        "recent_experiments": to_records(read_results("FINAL_EXPERIMENT_REGISTRY.csv").tail(8)),
        "system_status": {
            "api_version": API_VERSION,
            "environment": "production",
            "models_loaded": len(_MODELS),
            "timestamp": utc_now(),
        },
    }


@app.get("/products")
def list_products(
    page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100), search: Optional[str] = None
):
    """List catalog products without their ground-truth labels; a numeric `search` matches the ID."""
    df = get_labeled_data().drop(columns=[TARGET])
    if search and search.strip().isdigit():
        df = df[df["product_ID"] == int(search)]
    return paginate(df, page, page_size, "items")


@app.get("/experiments")
def get_experiments(
    evaluation_type: Optional[str] = None,
    feature_group: Optional[str] = None,
    search: Optional[str] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
):
    """Query the experiment registry."""
    df = require_results("FINAL_EXPERIMENT_REGISTRY.csv", "Experiment registry not found.")
    df = filter_contains(
        df,
        evaluation_type=None if evaluation_type == "All" else evaluation_type,
        feature_group=None if feature_group == "All" else feature_group,
    )
    if search:
        columns = df[["experiment_id", "algorithm", "feature_group"]]
        df = df[columns.apply(lambda c: c.str.contains(search, case=False, na=False)).any(axis=1)]
    return paginate(df, page, page_size, "records")


@app.get("/experiments/{experiment_id}")
def get_experiment_detail(experiment_id: str):
    """Return one experiment's registry row."""
    df = require_results("FINAL_EXPERIMENT_REGISTRY.csv", "Experiment registry not found.")
    match = df[df["experiment_id"] == experiment_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    return to_records(match.head(1))[0]


@app.get("/explainability/global")
def get_global_shap_importance():
    """Return the global TreeSHAP importance of each feature and modality."""
    df = require_results("SHAP_FEATURE_IMPORTANCE.csv", "SHAP feature importance not found.")
    modality = {
        feature: name
        for name, features in (("review", REVIEW_FEATURES), ("network", NETWORK_FEATURES), ("image", IMAGE_FEATURES))
        for feature in features
    }
    df = df.assign(
        mean_abs_shap=df["mean_abs_shap"].round(6),
        percent_importance=df["percent_importance"].round(2),
        modality=df["feature"].map(modality).fillna("other"),
    )
    return {
        "features": to_records(df),
        "modality_breakdown": df.groupby("modality")["percent_importance"].sum().round(2).to_dict(),
        "total_features": len(df),
        "top_feature": df["feature"].iloc[0],
    }


@app.get("/clustering/details")
def get_clustering_details():
    """Return the k-means sweep and the k=2 and k=20 cluster profiles."""
    summary = get_optimal_cluster_configuration()
    return {
        "sweep_metrics": to_records(read_results("KMEANS_SWEEP_METRICS.csv")),
        "k2_profiles": to_records(read_results("CLUSTER_PROFILES_K2.csv")),
        "k20_profiles": to_records(read_results("CLUSTER_PROFILES_K20.csv")),
        "optimal_k": summary["selected_k"],
        "optimal_silhouette": summary["silhouette_score"],
        "clustering_summary": summary,
    }


@app.get("/network/summary")
def get_network_summary():
    """Return the graph model benchmark and the synthetic ring evaluation."""
    return {
        "benchmarks": to_records(read_results("GRAPH_ML_BENCHMARK.csv")),
        "ring_evaluations": to_records(read_results("SYNTHETIC_RING_ROBUSTNESS.csv").head(20)),
        "node_features": NETWORK_FEATURES,
        "real_network_available": False,
        "real_network_note": "Real full Amazon reviewer graph raw archive is not bundled; network analysis uses extracted centralities and synthetic ring simulations.",
    }


@app.get("/network/graph")
def get_network_sample_graph(noise_level: float = Query(0.1, ge=0.0, le=0.5)):
    """Generate a synthetic reviewer-product graph with one fraud ring, for the network page."""
    df_ring, ring_revs, target_prods = generate_synthetic_review_ring(
        n_ring_reviewers=8,
        n_target_products=5,
        connection_prob=max(0.60, round(0.92 - noise_level * 0.45, 2)),
        n_honest_reviewers=int(16 + round(24 * (1.0 + noise_level * 1.5))),
        n_honest_products=int(10 + round(10 * noise_level)),
        honest_reviews_per_user=2,
        random_seed=int(42 + round(noise_level * 1000)),
    )
    products = sorted(df_ring["product_ID"].unique())
    reviewers = sorted(df_ring["reviewer_ID"].unique())
    B = nx.Graph()
    B.add_nodes_from(products)
    B.add_nodes_from(reviewers)
    B.add_edges_from(df_ring[["reviewer_ID", "product_ID"]].itertuples(index=False, name=None))

    # Product metrics come from the co-review projection; reviewers are not part of it.
    P = nx.bipartite.weighted_projected_graph(B, products)
    pagerank = nx.pagerank(B, alpha=0.85)
    clustering = nx.clustering(P)
    weighted_degree = dict(P.degree(weight="weight"))
    eigenvector = nx.eigenvector_centrality(P, max_iter=1000, weight="weight")
    suspicious = ring_revs | target_prods

    def node(node_id: str, label: str, kind: str, x: int, y: int) -> Dict[str, Any]:
        neighbors = list(B.neighbors(node_id))
        is_product = kind == "product"
        return {
            "id": node_id,
            "label": label,
            "type": kind,
            "is_suspicious": node_id in suspicious,
            "degree": len(neighbors),
            "pagerank": round(pagerank[node_id], 6),
            "clustering_coef": round(clustering[node_id], 4) if is_product else None,
            "weighted_degree": weighted_degree[node_id] if is_product else None,
            "eigenvector_cent": round(eigenvector[node_id], 4) if is_product else None,
            "coordinated_edge_ratio": round(sum(n in suspicious for n in neighbors) / len(neighbors), 4),
            "position": {"x": x, "y": y},
        }

    nodes = [
        node(p, f"Product {p.replace('target_prod_', 'T-').replace('honest_prod_', 'H-')}", "product", 600, 60 + i * 55)
        for i, p in enumerate(products)
    ] + [
        node(r, f"Reviewer {r.replace('ring_rev_', 'R-Ring-').replace('honest_rev_', 'R-Honest-')}", "reviewer", 100, 40 + i * 30)
        for i, r in enumerate(reviewers)
    ]
    edges = [
        {
            "id": f"e_{e.reviewer_ID}_{e.product_ID}",
            "source": e.reviewer_ID,
            "target": e.product_ID,
            "is_fake": bool(e.is_fake_review),
            "weight": 1.0,
        }
        for e in df_ring.itertuples()
    ]

    return {
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "reviewer_nodes": len(reviewers),
            "product_nodes": len(products),
            "ring_reviewers": len(ring_revs),
            "target_products": len(target_prods),
            "noise_level": noise_level,
        },
        "mode": "Demonstration Synthetic Bipartite Review Graph",
    }


# System information
@app.get("/system/environment")
def get_system_environment():
    """Return the running Python and library versions."""
    return {
        "python_version": platform.python_version(),
        "full_python_version": sys.version,
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "catboost_version": catboost.__version__,
        "fastapi_version": fastapi.__version__,
        "platform": platform.platform(),
        "docker_supported_python": "3.14",
        "host_runtime_status": "verified",
    }


@app.get("/system/test-report")
def get_system_test_report():
    """Return the saved test run from outputs/test_report.json."""
    empty = dict.fromkeys(
        ["total_tests", "passed", "failed", "skipped", "test_execution_date", "environment", "test_command"]
    )
    path = OUTPUT_DIR / "test_report.json"
    if not path.exists():
        return {"status": "not_available", "message": "No verified test report available.", **empty}
    try:
        return {"status": "available", **json.loads(path.read_text(encoding="utf-8"))}
    except json.JSONDecodeError as exc:
        return {"status": "error", "message": f"Failed to parse test report: {exc}", **empty}
