"""Model factory: every model the experiments use, with its default hyperparameters."""

from __future__ import annotations

from typing import Any

import catboost as cb
import lightgbm as lgb
import xgboost as xgb
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.config import RANDOM_SEED
from src.tabicl_model import TabICLWorkerClassifier

SEED = {"random_state": RANDOM_SEED}
FOREST = {"n_estimators": 100, "min_samples_split": 6, "min_samples_leaf": 3, "n_jobs": -1, **SEED}

MODELS: dict[str, tuple[type, dict[str, Any]]] = {
    "dummy": (DummyClassifier, {"strategy": "most_frequent"}),
    "logistic_regression": (LogisticRegression, {"max_iter": 1000, **SEED}),
    "random_forest": (RandomForestClassifier, {"max_depth": 40, **FOREST}),
    "svm_linear": (SVC, {"kernel": "linear", "probability": True, **SEED}),
    "svm_rbf": (SVC, {"kernel": "rbf", "probability": True, **SEED}),
    "xgboost": (
        xgb.XGBClassifier,
        {"eval_metric": "logloss", "n_estimators": 100, "max_depth": 6, "learning_rate": 0.1, **SEED},
    ),
    "lightgbm": (lgb.LGBMClassifier, {"n_estimators": 100, "learning_rate": 0.1, "verbose": -1, **SEED}),
    "catboost": (cb.CatBoostClassifier, {"iterations": 200, "learning_rate": 0.1, "verbose": 0, **SEED}),
    "tabicl": (TabICLWorkerClassifier, SEED),
}

# Exact parameters of the original classification.py, for reproducing its results
LEGACY_MODELS: dict[str, tuple[type, dict[str, Any]]] = {
    "logistic_regression": (LogisticRegression, {"max_iter": 400}),
    "random_forest": (RandomForestClassifier, {"max_depth": 40, **FOREST}),
    "svm_linear": (SVC, {"kernel": "linear", "probability": True}),
    "xgboost": (xgb.XGBClassifier, {}),
}


def _stacking() -> StackingClassifier:
    base = [
        ("lr", get_model("logistic_regression")),
        ("rf", get_model("random_forest", max_depth=20)),
        ("svc", get_model("svm_rbf")),
        ("xgb", xgb.XGBClassifier(eval_metric="logloss", n_estimators=100, max_depth=6, **SEED)),
    ]
    return StackingClassifier(base, final_estimator=LogisticRegression(**SEED), cv=5, n_jobs=-1)


def get_model(name: str, **overrides: Any) -> BaseEstimator:
    """Return an unfitted model by name; keyword arguments override its defaults."""
    if name == "stacking":
        return _stacking()
    if name not in MODELS:
        raise ValueError(f"Unknown model name: {name}")
    model_class, defaults = MODELS[name]
    return model_class(**{**defaults, **overrides})


def get_legacy_model(name: str) -> BaseEstimator:
    """Return a model with the original classification.py parameters."""
    if name not in LEGACY_MODELS:
        raise ValueError(f"Unknown legacy model name: {name}")
    model_class, params = LEGACY_MODELS[name]
    return model_class(**params)
