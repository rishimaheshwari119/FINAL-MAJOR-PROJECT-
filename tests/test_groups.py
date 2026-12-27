"""Tests for the search for extremist reviewer groups, on small made-up data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.graph.reviewer_groups import (
    FLAG_SCORE, SIGNALS, add_hidden_group, copied_share, find_groups, is_suspicious, link_reviewers, shuffle_reviewers,
)


def reviews(rows):
    return pd.DataFrame(rows, columns=["reviewer", "product", "rating", "day"])


@pytest.fixture
def crowd():
    """400 ordinary people with two random reviews each."""
    rng = np.random.default_rng(0)
    return reviews([(f"p{i}", f"item{rng.integers(200)}", float(rng.integers(1, 6)), rng.uniform(0, 3000)) for i in range(400) for _ in range(2)])


def ring(rating=5.0, gap=1.0):
    return reviews([(f"ring{m}", f"item{t}", rating, 100 + m * gap) for m in range(4) for t in range(3)])


def test_ring_is_found_with_exactly_its_members(crowd):
    (group,) = find_groups(pd.concat([crowd, ring()]))
    assert group["members"] == ["ring0", "ring1", "ring2", "ring3"]
    assert group["score"] == 100
    assert [group[name] for name in SIGNALS] == [1, 1, 1, 1]


def test_one_star_attack_counts_as_extreme_and_middling_ratings_do_not():
    assert find_groups(ring(rating=1.0))[0]["extreme"] == 1
    assert find_groups(ring(rating=3.0))[0]["extreme"] == 0


def test_signals_match_hand_calculation():
    # One of 12 reviews missing, reviews 30 days apart, and one unrelated review by ring0
    rows = pd.concat([ring(gap=30).iloc[:-1], reviews([("ring0", "other", 3.0, 0)])])
    group = find_groups(pd.concat([rows, reviews([("ring3", "item9", 2.0, 0)])]))[0]
    assert group["members"] == ["ring0", "ring1", "ring2"]  # ring3 shares only two products
    assert group["coverage"] == 1 and group["extreme"] == 1 and group["together"] == 0
    assert group["focus"] == pytest.approx(9 / 10)
    assert group["score"] == pytest.approx(100 * (1 + 0 + 1 + 0.9) / 4)


def test_two_shared_products_do_not_link_people():
    assert link_reviewers(ring()[lambda d: d["product"] != "item2"]).number_of_edges() == 0


def test_repeated_reviews_of_one_product_do_not_link_people():
    twice = pd.concat([ring()[lambda d: d["product"] != "item2"]] * 3)
    assert find_groups(twice) == []


def test_shuffling_keeps_the_counts_and_breaks_the_ring(crowd):
    everyone = pd.concat([crowd, ring()], ignore_index=True)
    shuffled = shuffle_reviewers(everyone, np.random.default_rng(1))
    pd.testing.assert_series_equal(everyone["reviewer"].value_counts().sort_index(), shuffled["reviewer"].value_counts().sort_index())
    assert all(g["score"] < FLAG_SCORE for g in find_groups(shuffled))


def test_hidden_group_without_disguise_is_flagged(crowd):
    hidden = add_hidden_group(crowd, np.random.default_rng(2), "hidden", 0.0, members=5, targets=4)
    assert len(hidden) == 20 and set(hidden["rating"]) == {5.0}
    group = find_groups(pd.concat([crowd, hidden]))[0]
    assert set(group["members"]) == set(hidden["reviewer"]) and group["score"] >= FLAG_SCORE


def test_two_rings_joined_by_one_link_stay_two_groups():
    """The bridge reviewers share three products, but that must not merge the rings."""
    other = ring().assign(reviewer=lambda d: "x" + d["reviewer"], product=lambda d: "x" + d["product"])
    first, second = ring()["reviewer"].iloc[0], other["reviewer"].iloc[0]
    bridge = pd.concat([ring().head(3).assign(reviewer=r, product=["b1", "b2", "b3"]) for r in (first, second)])
    groups = find_groups(pd.concat([ring(), other, bridge], ignore_index=True))
    assert len(groups) == 2 and all(len({m[0] == "x" for m in g["members"]}) == 1 for g in groups)


def test_copied_text_needs_two_writers_and_a_real_sentence():
    text = "This is the best brush that I have ever used."
    table = pd.DataFrame({"reviewer": ["a", "b", "c", "c"], "text": [text, text.upper(), "Great", None]})
    assert copied_share(table) == 0.5
    assert copied_share(table.assign(reviewer="a")) == 0  # one person repeating themselves
    assert is_suspicious(0, 0.5) and is_suspicious(FLAG_SCORE, 0) and not is_suspicious(FLAG_SCORE - 1, 0.1)


def test_groups_endpoint_hides_real_ids_and_is_consistent():
    from src.api.main import app

    data = TestClient(app).get("/groups").json()
    assert len(data["groups"]) == 50 and sum(g["flagged"] for g in data["groups"]) == 9
    for group in data["groups"]:
        assert group["flagged"] == is_suspicious(group["score"], group["copied_text"])
        assert group["score"] == pytest.approx(100 * np.mean(list(group["signals"].values())), abs=0.1)
        assert all(set(r) == {"reviewer", "product", "rating", "date"} for r in group["reviews"])
        assert max(r["reviewer"] for r in group["reviews"]) <= group["members"]
    assert data["shuffled"]["flagged"] == 0
    assert data["hidden_test"][0]["flagged"] == 1
