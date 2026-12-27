"""Find extremist reviewer groups in the raw Amazon reviews, and test the method with hidden made-up groups.

Usage: python src/experiments/run_reviewer_groups.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import EXPERIMENT_DIR, RANDOM_SEED
from src.data.data_loader import load_raw_reviews
from src.graph.reviewer_groups import (
    FLAG_COPIED, FLAG_SCORE, SIGNALS, add_hidden_group, copied_share, find_groups, group_targets, is_suspicious,
    shuffle_reviewers,
)

DISGUISES = (0.0, 0.25, 0.5, 0.75, 1.0)
GROUPS_PER_RUN, RUNS, SHUFFLES = 40, 3, 10
SHOWN_TARGETS = 12


def describe(group: dict, own: pd.DataFrame, number: int) -> dict:
    """What the dashboard shows. Reviewers, products and brands get neutral names: nobody here is proven guilty."""
    targets = group_targets(own)
    order = targets.groupby("product")["reviewer"].nunique().sort_values(ascending=False, kind="stable").index
    brands = targets["brand"].dropna().unique()
    dates = pd.to_datetime(targets["day"], unit="D")
    spread = targets.groupby("product")["day"].agg(np.ptp)
    shown = targets[targets["product"].isin(order[:SHOWN_TARGETS])]
    busiest = shown["reviewer"].value_counts().index[:SHOWN_TARGETS]
    return {
        "group_id": number,
        "score": round(group["score"], 1),
        "flagged": is_suspicious(group["score"], copied_share(targets)),
        "members": len(group["members"]),
        "targets": len(order),
        "brands": len(brands),
        "first_review": f"{dates.min():%Y-%m}",
        "last_review": f"{dates.max():%Y-%m}",
        "median_spread_days": round(float(spread.median()), 1),
        "signals": {name: round(float(group[name]), 3) for name in SIGNALS},
        "five_star": round(float(targets["rating"].eq(5).mean()), 3),
        "one_star": round(float(targets["rating"].eq(1).mean()), 3),
        "verified": round(float(targets["verified"].mean()), 3),
        "copied_text": round(copied_share(targets), 3),
        "reviews": [
            {
                "reviewer": int(busiest.get_loc(row.reviewer)) + 1,
                "product": int(order.get_loc(row.product)) + 1,
                "rating": int(row.rating),
                "date": f"{pd.Timestamp(row.day, unit='D'):%Y-%m-%d}",
            }
            for row in shown[shown["reviewer"].isin(busiest)].itertuples()
        ],
    }


def behaviour(name: str, rows: pd.DataFrame) -> dict:
    return {
        "reviews_from": name,
        "reviews": len(rows),
        "five_star": rows["rating"].eq(5).mean(),
        "one_star": rows["rating"].eq(1).mean(),
        "verified": rows["verified"].mean(),
        "median_words": rows["text"].fillna("").str.split().str.len().median(),
        "helpful_votes": rows["helpful"].mean(),
    }


def hide_and_seek(reviews: pd.DataFrame, level: int, run: int) -> tuple[int, int]:
    """Hide made-up groups among the real reviews. Returns how many come back, and how many reach the flag score."""
    linked = flagged = 0
    rng = np.random.default_rng([RANDOM_SEED, level, run])
    hidden = [
        add_hidden_group(reviews, rng, f"hidden{i}", DISGUISES[level], int(rng.integers(3, 9)), int(rng.integers(3, 7)))
        for i in range(GROUPS_PER_RUN)
    ]
    found = find_groups(pd.concat([reviews, *hidden], ignore_index=True))
    for made_up in hidden:
        names = set(made_up["reviewer"])
        # Found means that a group and the made-up one share at least half of all their members.
        hits = [g for g in found if 2 * len(names & set(g["members"])) >= len(names | set(g["members"]))]
        linked += bool(hits)
        flagged += any(g["score"] >= FLAG_SCORE for g in hits)
    return linked, flagged


def test_hidden_groups(reviews: pd.DataFrame) -> pd.DataFrame:
    jobs = [(level, run) for level in range(len(DISGUISES)) for run in range(RUNS)]
    counts = Parallel(n_jobs=4)(delayed(hide_and_seek)(reviews, *job) for job in jobs)
    per_run = pd.DataFrame(counts, columns=["found", "flagged"]) / GROUPS_PER_RUN
    table = per_run.groupby([DISGUISES[level] for level, _ in jobs]).mean().rename_axis("disguise").reset_index()
    table.insert(1, "hidden_groups", RUNS * GROUPS_PER_RUN)
    return table


def main() -> None:
    reviews = load_raw_reviews().drop_duplicates(["reviewer", "product"], ignore_index=True)
    print(len(reviews), "reviews,", reviews["reviewer"].nunique(), "reviewers,", reviews["product"].nunique(), "products")
    groups = find_groups(reviews)
    own = [reviews[reviews["reviewer"].isin(g["members"])] for g in groups]
    details = [describe(g, o, i + 1) for i, (g, o) in enumerate(zip(groups, own))]

    slim = reviews[["reviewer", "product", "rating", "day"]]
    shuffled = []
    for run in range(SHUFFLES):
        shuffled.append([g["score"] for g in find_groups(shuffle_reviewers(slim, np.random.default_rng([RANDOM_SEED, run])))])
    print("shuffled:", [(len(s), round(max(s, default=0), 1)) for s in shuffled])
    tests = test_hidden_groups(slim)
    print(tests.to_string(index=False))
    tests.round(4).to_csv(EXPERIMENT_DIR / "REVIEWER_GROUP_TEST.csv", index=False)

    flagged, others = (
        pd.concat([group_targets(o) for d, o in zip(details, own) if d["flagged"] == wanted]) for wanted in (True, False)
    )
    table = pd.DataFrame([behaviour("Flagged groups", flagged), behaviour("Other groups", others), behaviour("All reviews", reviews)])
    table.round(4).to_csv(EXPERIMENT_DIR / "REVIEWER_GROUP_BEHAVIOUR.csv", index=False)
    print(table.round(3).to_string(index=False))

    (EXPERIMENT_DIR / "REVIEWER_GROUPS.json").write_text(json.dumps({
        "source": "Amazon Reviews 2023, All Beauty (McAuley Lab, UCSD)",
        "reviews": len(reviews),
        "reviewers": int(reviews["reviewer"].nunique()),
        "products": int(reviews["product"].nunique()),
        "flag_score": FLAG_SCORE,
        "flag_copied": FLAG_COPIED,
        "signals": SIGNALS,
        "groups": details,
        "shuffled": {
            "runs": SHUFFLES,
            "groups": sum(map(len, shuffled)),
            "flagged": sum(score >= FLAG_SCORE for s in shuffled for score in s),
            "highest_score": round(max((max(s, default=0) for s in shuffled), default=0), 1),
        },
    }, indent=1))
    for d in details:
        print({k: v for k, v in d.items() if k not in ("reviews", "signals")})


if __name__ == "__main__":
    main()
