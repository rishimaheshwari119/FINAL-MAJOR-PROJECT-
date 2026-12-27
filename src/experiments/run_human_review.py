"""Choose each voting model's human-review band on development data, then report it on the holdout.

Usage: python src/experiments/run_human_review.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_STRUCTURED_FEATURES, CV_SPLITS, EXPERIMENT_DIR, MODEL_DIR, RANDOM_SEED, TARGET
from src.data.data_loader import load_product_data, split_dev_test
from src.evaluation.human_review import VOTING_MODELS, choose_half_width, score_band, vote_table


def main() -> None:
    dev, test = split_dev_test(load_product_data())
    folds = StratifiedKFold(CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    rows, holdout = [], {}
    for name in VOTING_MODELS:
        saved = joblib.load(MODEL_DIR / f"{name}_pipeline.joblib")
        out_of_fold = cross_val_predict(
            clone(saved), dev[ALL_STRUCTURED_FEATURES], dev[TARGET], cv=folds, method="predict_proba"
        )[:, 1]
        holdout[name] = saved.predict_proba(test[ALL_STRUCTURED_FEATURES])[:, 1]
        half_width = choose_half_width(dev[TARGET], out_of_fold)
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
    votes = vote_table(test[TARGET], pd.DataFrame(holdout))
    votes.to_csv(EXPERIMENT_DIR / "MODEL_VOTE_AGREEMENT.csv", index=False)
    print(votes.to_string(index=False))


if __name__ == "__main__":
    main()
