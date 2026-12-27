"""Explanations, human review, model votes, bulk check and error analysis."""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import DEFAULT_MODEL, MODEL_REGISTRY, app
from src.config import ALL_STRUCTURED_FEATURES, EXPERIMENT_DIR, TARGET
from src.data.data_loader import load_product_data, split_dev_test
from src.evaluation.explainability import FEATURE_LABELS, shapley_effects
from src.evaluation.human_review import VOTING_MODELS, accuracy_lower_bound, choose_half_width, score_band
from src.evaluation.metrics import area_under_risk_coverage, extra_metrics

client = TestClient(app)


@pytest.fixture(scope="module")
def holdout() -> pd.DataFrame:
    return split_dev_test(load_product_data())[1]


def predict(product: pd.Series, model: str = DEFAULT_MODEL, **changes) -> dict:
    needed = MODEL_REGISTRY[model]["required_features"]
    features = {**product[needed].astype(float).to_dict(), **changes}
    payload = {"displayed_rating": 4.0, "model_name": model, "features": features}
    response = client.post("/predict/product", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def test_shapley_effects_match_the_exact_answer():
    """For f = 2a + bc from zero, the exact Shapley values are 2a, bc/2 and bc/2."""
    typical, effects = shapley_effects(lambda X: 2 * X[:, 0] + X[:, 1] * X[:, 2], np.array([1.0, 2, 3]), np.zeros(3))
    assert typical == 0
    assert effects == pytest.approx([2, 3, 3])


@pytest.mark.parametrize("model", [*VOTING_MODELS, "review_network_image_stacking", "network_only_xgboost"])
def test_effects_add_up_to_the_score_for_every_kind_of_model(holdout, model):
    result = predict(holdout.iloc[0], model)
    total = result["p_typical"] + sum(e["effect"] for e in result["effects"])
    assert total == pytest.approx(result["p_fake"], abs=2e-4)
    assert len(result["effects"]) == len(MODEL_REGISTRY[model]["required_features"])


def test_every_feature_has_a_plain_label():
    assert set(FEATURE_LABELS) == set(ALL_STRUCTURED_FEATURES)


def test_review_band_is_the_narrowest_that_reaches_the_target():
    y, p = np.array([1, 1, 0, 0, 1, 0]), np.array([0.9, 0.8, 0.1, 0.2, 0.45, 0.55])
    assert choose_half_width(y, p, target=1.0, confidence=None) == 0.06
    assert score_band(y, p, 0.06)["review_share"] == pytest.approx(2 / 6)


def test_safety_margin_asks_for_more_than_the_measured_accuracy():
    assert accuracy_lower_bound(90, 100) < 0.9 < accuracy_lower_bound(950, 1000)
    assert accuracy_lower_bound(0, 10) == 0
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    assert choose_half_width(y, p) > choose_half_width(y, p, confidence=None)


def test_extra_metrics_reward_errors_that_sit_near_the_middle():
    y = np.array([1, 1, 0, 0])
    unsure_error, sure_error = np.array([0.9, 0.45, 0.1, 0.2]), np.array([0.9, 0.05, 0.4, 0.2])
    assert area_under_risk_coverage(y, unsure_error) == pytest.approx((0 + 0 + 0 + 1 / 4) / 4)
    assert area_under_risk_coverage(y, sure_error) > area_under_risk_coverage(y, unsure_error)
    assert extra_metrics(y, np.array([0.9, 0.8, 0.1, 0.2]))["mcc"] == 1


def test_saved_review_band_matches_the_model_and_the_decision(holdout):
    band = pd.read_csv(EXPERIMENT_DIR / "HUMAN_REVIEW_BANDS.csv").set_index("model_name").loc[DEFAULT_MODEL]
    results = client.post("/predict/bulk", json={"csv": holdout.to_csv(index=False)}).json()["results"]
    scores = pd.DataFrame(results).assign(product_ID=lambda d: d["product_ID"].astype(int))
    scores = scores.merge(holdout[["product_ID", TARGET]], on="product_ID")
    decided = scores[scores["decision"] != "REVIEW"]
    assert 1 - len(decided) / len(scores) == pytest.approx(band["holdout_review_share"], abs=1e-3)
    accuracy = ((decided["decision"] == "FAKE") == (decided[TARGET] == 1)).mean()
    assert accuracy == pytest.approx(band["holdout_accuracy_decided"], abs=1e-3)
    assert accuracy > band["holdout_accuracy_all"]


def test_what_if_changes_the_score_and_ranges_cover_every_feature(holdout):
    ranges = client.get("/features/ranges").json()
    assert set(ranges) == set(ALL_STRUCTURED_FEATURES)
    assert all(r["low"] <= r["typical"] <= r["high"] for r in ranges.values())
    product = holdout.set_index("product_ID").loc[1080]
    lowered = predict(product, eigenvector_cent=ranges["eigenvector_cent"]["low"])
    assert lowered["p_fake"] < predict(product)["p_fake"]


def test_votes(holdout):
    data = client.get("/products/1080/votes").json()
    assert [v["model_name"] for v in data["votes"]] == list(VOTING_MODELS)
    assert data["fake_votes"] == sum(v["p_fake"] >= 0.5 for v in data["votes"])
    assert data["same_split_on_holdout"]["fake_votes"] == data["fake_votes"]
    assert client.get("/products/999999999/votes").status_code == 404
    assert pd.read_csv(EXPERIMENT_DIR / "MODEL_VOTE_AGREEMENT.csv")["products"].sum() == len(holdout)


def test_bulk_sample_can_be_uploaded_and_hides_labels():
    sample = client.get("/bulk/sample").json()["csv"]
    assert TARGET not in pd.read_csv(io.StringIO(sample)).columns
    data = client.post("/predict/bulk", json={"csv": sample}).json()
    scores = [r["p_fake"] for r in data["results"]]
    assert len(scores) == 25 and scores == sorted(scores, reverse=True)
    assert data["skipped"] == []


def test_bulk_reports_bad_rows_instead_of_guessing(holdout):
    df = holdout.head(4)[ALL_STRUCTURED_FEATURES].astype(object).reset_index(drop=True)
    df.loc[1, "w_degree"] = "many"
    df.loc[2, "pagerank"] = None
    data = client.post("/predict/bulk", json={"csv": df.to_csv(index=False)}).json()
    assert data["skipped"] == [{"row": 3, "columns": ["w_degree"]}, {"row": 4, "columns": ["pagerank"]}]
    assert {r["product_ID"] for r in data["results"]} == {"row 2", "row 5"}


@pytest.mark.parametrize("csv, message", [
    ("a,b\n1,2\n", "missing 28 columns"),
    (",".join(ALL_STRUCTURED_FEATURES) + "\n", "1 to 5000 products"),
    ('a,b\n"1,2\n3', "not a readable CSV"),
])
def test_bulk_rejects_unusable_files(csv, message):
    response = client.post("/predict/bulk", json={"csv": csv})
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_error_summary_counts_every_holdout_mistake(holdout):
    data = client.get("/errors/summary").json()
    wrong = data["missed_fakes"]["count"] + data["false_alarms"]["count"]
    assert data["correct"] + wrong == data["holdout_products"] == len(holdout)
    labels = holdout.set_index("product_ID")[TARGET]
    for group, label, sign in (("missed_fakes", 1, -1), ("false_alarms", 0, 1)):
        for example in data[group]["examples"]:
            assert labels[example["product_ID"]] == label
            assert (example["p_fake"] >= 0.5) == (label == 0)
            assert example["reasons"][0]["effect"] * sign > 0
