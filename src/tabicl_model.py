"""TabICLv2 as a scikit-learn classifier that runs in its own process.

PyTorch and XGBoost/LightGBM load different OpenMP libraries. On macOS, using both in one
process crashes it, so all TabICL work happens in a single long-lived worker process.
This module must therefore not import xgboost, lightgbm or src.models.
"""

from __future__ import annotations

import os
import threading
import time
from functools import lru_cache

import joblib
import numpy as np
from joblib.externals.loky import ProcessPoolExecutor
from sklearn.base import BaseEstimator, ClassifierMixin

_FITTED: dict = {}  # worker side: the last fitted model, by training-set key


def _exit_with_parent() -> None:
    """Stop the worker when its parent is gone, even if the parent was killed by a signal."""
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


@lru_cache(maxsize=1)
def _worker() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=1, initializer=_exit_with_parent)


def _predict_proba(key: str, X_train: np.ndarray, y_train: np.ndarray, seed: int, X: np.ndarray) -> np.ndarray:
    """Runs in the worker process."""
    if key not in _FITTED:
        from tabicl import TabICLClassifier

        # CPU gives repeatable results on any machine; "repr" caches the training rows for later calls.
        # batch_size=1 gives the same predictions as the default 8 with less than half the memory.
        model = TabICLClassifier(device="cpu", kv_cache="repr", batch_size=1, random_state=seed)
        _FITTED.clear()
        _FITTED[key] = model.fit(X_train, y_train)
    return _FITTED[key].predict_proba(X)


class TabICLWorkerClassifier(ClassifierMixin, BaseEstimator):
    """TabICLv2 predicts from labelled rows given as context, so fit() only stores them."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64)
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        self.key_ = joblib.hash((self.X_, self.y_, self.random_state))
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return _worker().submit(_predict_proba, self.key_, self.X_, self.y_, self.random_state, X).result()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
