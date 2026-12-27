"""Choose each voting model's human-review band on development data, then report it on the holdout.

Also compares ways to choose the band on repeated halves of the development data, and reports extra metrics.

Usage: python src/experiments/run_human_review.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_STRUCTURED_FEATURES, CV_SPLITS, EXPERIMENT_DIR, MODEL_DIR, RANDOM_SEED, TARGET
from src.data.data_loader import load_product_data, split_dev_test
from src.evaluation.human_review import (
    CONFIDENCE, TARGET_ACCURACY, VOTING_MODELS, accuracy_lower_bound, choose_half_width, score_band, vote_table,
)
from src.evaluation.metrics import extra_metrics

REPEATS = 300


def choose_conformal_band(y: np.ndarray, p: np.ndarray, confidence: float | None = CONFIDENCE) -> tuple[float, float]:
    """Smallest band in which label-conditional conformal prediction keeps both labels and the target is met."""
    fake, genuine = np.sort(p[y == 1]), np.sort(p[y == 0])
    best, best_share = (0.0, 1.0), 1.0
    for error_rate in np.arange(0.01, 0.31, 0.0025):
        low = fake[max(int(error_rate * (len(fake) + 1)) - 1, 0)]
        high = genuine[-max(int(error_rate * (len(genuine) + 1)), 1)]
        if low > high:  # some products would get no label at all
            break
        low, high = min(low, 0.5), max(high, 0.5)
        decided = (p < low) | (p > high)
        correct, total = ((p >= 0.5) == (y == 1))[decided].sum(), decided.sum()
        accuracy = correct / max(total, 1) if confidence is None else accuracy_lower_bound(correct, total, confidence)
        if accuracy >= TARGET_ACCURACY and 1 - decided.mean() < best_share:
            best, best_share = (float(low), float(high)), 1 - decided.mean()
    return best


def compare_rules(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Choose the band on one half of the development data and check it on the other, many times."""
    rules = {
        "band": lambda y, p: (0.5 - (h := choose_half_width(y, p, confidence=None)), 0.5 + h),
        "band + margin": lambda y, p: (0.5 - (h := choose_half_width(y, p)), 0.5 + h),
        "conformal": lambda y, p: choose_conformal_band(y, p, None),
        "conformal + margin": choose_conformal_band,
    }
    rng = np.random.default_rng(RANDOM_SEED)
    results = {name: [] for name in rules}
    for _ in range(REPEATS):
        order = rng.permutation(len(y))
        half, rest = order[: len(y) // 2], order[len(y) // 2 :]
        for name, rule in rules.items():
            low, high = rule(y[half], p[half])
            decided = (p[rest] <= low) | (p[rest] >= high)
            says_fake, is_fake = p[rest] >= 0.5, y[rest] == 1
            results[name].append((
                (says_fake == is_fake)[decided].mean(), 1 - decided.mean(),
                (says_fake & decided)[~is_fake].mean(), (~says_fake & decided)[is_fake].mean(),
            ))
    rows = []
    for name, runs in results.items():
        accuracy, share, false_alarms, missed = np.array(runs).T
        rows.append({
            "rule": name, "accuracy_decided": accuracy.mean(), "runs_reaching_target": (accuracy >= TARGET_ACCURACY).mean(),
            "review_share": share.mean(), "false_alarm_rate": false_alarms.mean(), "missed_rate": missed.mean(),
        })
    return rows


def main() -> None:
    dev, test = split_dev_test(load_product_data())
    folds = StratifiedKFold(CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    rows, holdout, rule_rows, metric_rows = [], {}, [], []
    for name in VOTING_MODELS:
        saved = joblib.load(MODEL_DIR / f"{name}_pipeline.joblib")
        out_of_fold = cross_val_predict(
            clone(saved), dev[ALL_STRUCTURED_FEATURES], dev[TARGET], cv=folds, method="predict_proba"
        )[:, 1]
        holdout[name] = saved.predict_proba(test[ALL_STRUCTURED_FEATURES])[:, 1]
        half_width = choose_half_width(dev[TARGET], out_of_fold)
        rule_rows += [{"model_name": name, **row} for row in compare_rules(dev[TARGET].to_numpy(), out_of_fold)]
        metric_rows.append({"model": VOTING_MODELS[name], **extra_metrics(test[TARGET], holdout[name])})
        dev_scores = score_band(dev[TARGET], out_of_fold, half_width)
        test_scores = score_band(test[TARGET], holdout[name], half_width)
        rows.append({
            "model_name": name,
            "half_width": half_width,
            **{f"dev_{k}": v for k, v in dev_scores.items()},
            **{f"holdout_{k}": v for k, v in test_scores.items()},
        })
        print(name, rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(EXPERIMENT_DIR / "HUMAN_REVIEW_BANDS.csv", index=False)
    pd.DataFrame(rule_rows).round(4).to_csv(EXPERIMENT_DIR / "REVIEW_RULE_TEST.csv", index=False)
    print(pd.DataFrame(rule_rows).round(4).to_string(index=False))
    pd.DataFrame(metric_rows).round(4).to_csv(EXPERIMENT_DIR / "EXTRA_METRICS.csv", index=False)
    print(pd.DataFrame(metric_rows).round(4).to_string(index=False))
    votes = vote_table(test[TARGET], pd.DataFrame(holdout))
    votes.to_csv(EXPERIMENT_DIR / "MODEL_VOTE_AGREEMENT.csv", index=False)
    print(votes.to_string(index=False))


if __name__ == "__main__":
    main()
