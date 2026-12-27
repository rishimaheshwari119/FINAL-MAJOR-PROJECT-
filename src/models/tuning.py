"""Optuna hyperparameter tuning. Each trial is scored by stratified 5-fold CV on development data."""

from __future__ import annotations

import logging
from typing import Any, Callable

import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import RANDOM_SEED
from src.models.classifiers import get_model

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

SEARCH_SPACES: dict[str, Callable[[optuna.Trial], dict[str, Any]]] = {
    "random_forest": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
        "max_depth": t.suggest_int("max_depth", 10, 45, step=5),
        "min_samples_split": t.suggest_int("min_samples_split", 2, 8),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 4),
    },
    "xgboost": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 50, 250, step=50),
        "max_depth": t.suggest_int("max_depth", 3, 9),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0, step=0.1),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0, step=0.1),
    },
    "lightgbm": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 50, 250, step=50),
        "max_depth": t.suggest_int("max_depth", 3, 10),
        "num_leaves": t.suggest_int("num_leaves", 15, 63),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0, step=0.1),
    },
}
# LightGBM ignores `subsample` unless bagging is switched on with subsample_freq.
FIXED_PARAMS = {"lightgbm": {"subsample_freq": 1}}


def tune_model(
    name: str, X: pd.DataFrame, y: pd.Series, n_trials: int = 20, scoring: str = "f1"
) -> dict[str, Any]:
    """Return the best parameters and CV score; `scoring` is any sklearn scorer name."""
    fixed = FIXED_PARAMS.get(name, {})
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    def objective(trial: optuna.Trial) -> float:
        model = get_model(name, **SEARCH_SPACES[name](trial), **fixed)
        return cross_val_score(model, X, y, cv=folds, scoring=scoring).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials)
    params = {**study.best_params, **fixed}
    logger.info("Best %s (%s=%.4f): %s", name, scoring, study.best_value, params)
    return {"params": params, "best_score": study.best_value}
