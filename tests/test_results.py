"""Checks that published numbers are the ones the code and data actually produce."""

import re
import sys

import joblib
import networkx as nx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from scripts.update_results_tables import DOCS, build_tables
from src.api.main import app
from src.config import ALL_STRUCTURED_FEATURES, EXPERIMENT_DIR, MODEL_DIR, PROJECT_ROOT, TARGET
from src.data.data_loader import load_product_data, split_dev_test
from src.experiments.run_gnn_experiments import graphsage_holdout_probabilities

client = TestClient(app)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(EXPERIMENT_DIR / name)


def test_graphsage_scores_line_up_with_test_labels():
    df = load_product_data(with_images=False)
    dev, test = split_dev_test(df)
    prob, _, _ = graphsage_holdout_probabilities(df, dev, test)
    auc = roc_auc_score(test[TARGET], prob)
    assert auc > 0.8  # misaligned rows give about 0.5

    saved = read("GRAPH_ML_BENCHMARK.csv").set_index("model")["roc_auc"]
    assert auc == pytest.approx(saved["Genuine Trainable GraphSAGE (Neural GNN)"], abs=0.005)


def test_calibration_file_comes_from_the_real_holdout():
    cal = read("CALIBRATION_EVALUATION.csv").set_index("calibration_method")
    assert cal["roc_auc"].min() > 0.9
    ece = cal["expected_calibration_error"]
    assert ece["Isotonic Regression Calibration"] < ece["Raw (Uncalibrated)"]


def test_registry_synthetic_scores_match_the_simulation():
    registry = read("FINAL_EXPERIMENT_REGISTRY.csv").set_index("experiment_id")
    ring = read("SYNTHETIC_RING_ROBUSTNESS.csv")
    ring = ring[ring["heuristic_strategy"].str.startswith("Balanced")]
    row = registry.loc["synthetic_fraud_ring_robustness"]
    assert row["accuracy"] == pytest.approx(ring["accuracy"].mean(), abs=1e-4)
    assert row["fake_f1"] == pytest.approx(ring["f1_score"].mean(), abs=1e-4)
    demo = registry.loc["standalone_demonstration_workflow", ["accuracy", "roc_auc", "fake_f1"]]
    assert demo.isna().all()


def test_dashboard_best_model_is_chosen_by_cross_validation():
    best_cv = read("CV_RESULTS_SUMMARY.csv").sort_values("fake_f1_mean").iloc[-1]
    overview = client.get("/dashboard/overview").json()
    assert overview["model_statistics"]["best_validated_model"] == f"{best_cv['model']} ({best_cv['feature_group']})"


def test_product_details_flag_training_products():
    dev, test = split_dev_test(load_product_data())
    for frame, expected in ((dev, True), (test, False)):
        product_id = int(frame["product_ID"].iloc[0])
        assert client.get(f"/products/{product_id}").json()["in_training_data"] is expected


@pytest.mark.parametrize("noise", [0.0, 0.1, 0.4])
def test_network_graph_centralities_are_computed_from_its_edges(noise):
    graph = client.get(f"/network/graph?noise_level={noise}").json()
    products = [n for n in graph["nodes"] if n["type"] == "product"]
    bipartite = nx.Graph((e["source"], e["target"]) for e in graph["edges"])
    projection = nx.bipartite.weighted_projected_graph(bipartite, [n["id"] for n in products])
    eigenvector = nx.eigenvector_centrality(projection, max_iter=1000, weight="weight")
    for node in products:
        assert node["weighted_degree"] == projection.degree(node["id"], weight="weight")
        assert node["eigenvector_cent"] == pytest.approx(eigenvector[node["id"]], abs=1e-3)


def test_doc_tables_match_result_files():
    tables = build_tables()
    found = 0
    for doc in DOCS:
        text = (PROJECT_ROOT / doc).read_text(encoding="utf-8")
        for name, body in re.findall(r"<!-- results:(\w+) -->\n(.*?)\n<!-- /results:\1 -->", text, re.S):
            assert body == tables[name], f"{doc}: run scripts/update_results_tables.py"
            found += 1
    assert found >= len(DOCS)


def test_tabicl_runs_next_to_xgboost_and_reproduces_its_score():
    """PyTorch and XGBoost crash if they share a process, so TabICL must stay in its worker."""
    joblib.load(MODEL_DIR / "review_network_image_xgboost_pipeline.joblib")
    model = joblib.load(MODEL_DIR / "review_network_image_tabicl_pipeline.joblib")
    _, test = split_dev_test(load_product_data())
    auc = roc_auc_score(test[TARGET], model.predict_proba(test[ALL_STRUCTURED_FEATURES])[:, 1])
    results = read("EXPERIMENT_RESULTS.csv").set_index(["model", "feature_group"])["roc_auc"]
    assert auc == pytest.approx(results["tabicl", "review_network_image"], abs=1e-3)
    assert "torch" not in sys.modules
