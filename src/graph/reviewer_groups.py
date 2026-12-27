"""Find groups of reviewers who give extreme ratings to the same products (extremist cohorts).

Reviews need the columns reviewer, product, rating and day (a number of days).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from src.config import RANDOM_SEED

MIN_SHARED = 3  # products two reviewers must have in common to be linked
MIN_MEMBERS = 3
RESOLUTION = 0.1  # a community is kept together only if more than about 10% of its pairs are linked
MAX_REVIEWERS = 500  # a product with more active reviewers than this says little about who belongs together
WINDOW_DAYS = 14
FLAG_SCORE = 70
FLAG_COPIED = 0.25  # share of reviews with a text that another member posted too
SIGNALS = {
    "extreme": "Share of the group's reviews of its targets that give 5 or 1 star",
    "together": f"Share written within {WINDOW_DAYS} days of another member's review of the same product",
    "coverage": "Share of member-target pairs that have a review",
    "focus": "Share of everything the members wrote that is about the targets",
}


def link_reviewers(reviews: pd.DataFrame) -> nx.Graph:
    """Link two reviewers who reviewed at least MIN_SHARED of the same products."""
    pairs = reviews[["reviewer", "product"]].drop_duplicates()
    active = pairs[pairs.groupby("reviewer")["product"].transform("size") >= MIN_SHARED]
    shared: Counter = Counter()
    for reviewers in active.groupby("product")["reviewer"].apply(sorted):
        if len(reviewers) <= MAX_REVIEWERS:
            shared.update(combinations(reviewers, 2))
    graph = nx.Graph()
    graph.add_weighted_edges_from((a, b, n) for (a, b), n in shared.items() if n >= MIN_SHARED)
    return graph


def group_targets(own: pd.DataFrame) -> pd.DataFrame:
    """The members' reviews of products that at least two of them reviewed."""
    return own[own.groupby("product")["reviewer"].transform("nunique") >= 2]


def score_group(own: pd.DataFrame) -> dict[str, float]:
    """Four signals between 0 and 1, and their average as a score from 0 to 100."""
    targets = group_targets(own)
    gaps = [
        np.min(np.abs(np.subtract.outer(days, days)) + np.diag(np.full(len(days), np.inf)), axis=1)
        for days in targets.groupby("product")["day"].apply(np.asarray)
    ]
    signals = {
        "extreme": targets["rating"].isin([1, 5]).mean(),
        "together": (np.concatenate(gaps) <= WINDOW_DAYS).mean(),
        "coverage": len(targets) / (own["reviewer"].nunique() * targets["product"].nunique()),
        "focus": len(targets) / len(own),
    }
    return {**signals, "score": 100 * float(np.mean(list(signals.values())))}


def copied_share(targets: pd.DataFrame) -> float:
    """Share of the group's reviews whose exact text (over 30 characters) another member also posted."""
    text = targets["text"].fillna("").str.strip().str.lower()
    writers = targets["reviewer"].groupby(text).transform("nunique")
    return float(((writers > 1) & (text.str.len() > 30)).mean())


def is_suspicious(score: float, copied: float) -> bool:
    return score >= FLAG_SCORE or copied >= FLAG_COPIED


def find_groups(reviews: pd.DataFrame) -> list[dict]:
    """Return every candidate group with its members, signals and score, most suspicious first."""
    reviews = reviews.drop_duplicates(["reviewer", "product"])
    graph = link_reviewers(reviews)
    own = {r: g for r, g in reviews[reviews["reviewer"].isin(graph)].groupby("reviewer")}
    groups = []
    for members in nx.community.leiden_communities(graph, weight=None, resolution=RESOLUTION, seed=RANDOM_SEED):
        if len(members) >= MIN_MEMBERS:
            groups.append({"members": sorted(members), **score_group(pd.concat([own[m] for m in sorted(members)]))})
    return sorted(groups, key=lambda g: (-g["score"], g["members"]))


def add_hidden_group(
    reviews: pd.DataFrame, rng: np.random.Generator, name: str, disguise: float, members: int, targets: int
) -> pd.DataFrame:
    """Reviews of a made-up paid group on real products. `disguise` (0 to 1) says how hard it tries to look normal."""
    products = rng.choice(reviews["product"].unique(), targets, replace=False)
    start = rng.uniform(reviews["day"].quantile(0.1), reviews["day"].quantile(0.9))
    typical = reviews[["product", "rating", "day"]]
    rows = []
    for m in range(members):
        reviewer = f"{name}_{m}"
        for product in products:
            if rng.random() < disguise / 3:  # skips some targets
                continue
            rating = 4.0 if rng.random() < disguise / 2 else 5.0
            rows.append((reviewer, product, rating, start + rng.uniform(0, 7 + 120 * disguise)))
        # Ordinary reviews of random products to hide behind
        cover = typical.iloc[rng.integers(len(typical), size=rng.poisson(6 * disguise))]
        rows += [(reviewer, *row) for row in cover.itertuples(index=False)]
    return pd.DataFrame(rows, columns=["reviewer", "product", "rating", "day"])


def shuffle_reviewers(reviews: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Deal the reviews out at random. Everyone keeps their number of reviews and every product keeps its reviews."""
    return reviews.assign(reviewer=rng.permutation(reviews["reviewer"].to_numpy()))
