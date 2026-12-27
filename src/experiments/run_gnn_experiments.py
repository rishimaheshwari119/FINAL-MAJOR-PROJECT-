"""Compare graph models with the plain table model on the same 80/20 split.

The graph links each product to its 6 nearest neighbours by network features. It is not the
real co-review graph, which needs the raw review file that we do not have locally.
Everything is fitted on development products and scored on the holdout.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import catboost as cb
import networkx as nx
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import EXPERIMENT_DIR, NETWORK_FEATURES, REVIEW_FEATURES, TARGET, RANDOM_SEED
from src.data.data_loader import load_product_data, split_dev_test
from src.graph.gnn_models import (
    TrainableGraphSAGE,
    generate_node2vec_walks,
    train_node2vec_embeddings,
    compute_spectral_graph_embeddings,
    KNNNeighborAggregator,
)
from src.evaluation.metrics import compute_all_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("gnn_benchmark")


def graphsage_holdout_probabilities(
    df: pd.DataFrame, df_dev: pd.DataFrame, df_test: pd.DataFrame
) -> tuple[np.ndarray, float, float]:
    """Train GraphSAGE on dev nodes; return (P(fake) in df_test row order, train s, inference s).

    df must have a RangeIndex, so the index labels of df_dev and df_test are row positions in df.
    """
    dev_pos, test_pos = df_dev.index.values, df_test.index.values
    features = REVIEW_FEATURES + NETWORK_FEATURES
    X = StandardScaler().fit(df_dev[features]).transform(df[features])
    net = StandardScaler().fit(df_dev[NETWORK_FEATURES]).transform(df[NETWORK_FEATURES])
    adj = NearestNeighbors(n_neighbors=6, metric="cosine").fit(net).kneighbors_graph(net).toarray()

    # 85% of dev trains the network, 15% is used for early stopping
    n_train = int(len(dev_pos) * 0.85)
    train_mask, val_mask = np.zeros((2, len(df)), dtype=bool)
    train_mask[dev_pos[:n_train]] = True
    val_mask[dev_pos[n_train:]] = True

    t0 = time.perf_counter()
    sage = TrainableGraphSAGE(in_dim=len(features), hidden_dim=32, out_dim=16, lr=0.01, seed=RANDOM_SEED)
    sage.fit(X, adj, df[TARGET].values, train_mask=train_mask, val_mask=val_mask, max_epochs=120, patience=15)
    t1 = time.perf_counter()
    prob = sage.predict_proba(X, adj)
    # Positions, not a boolean mask: a mask returns df order, which does not match df_test's labels.
    return prob[test_pos], t1 - t0, time.perf_counter() - t1


def xgb_model() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(eval_metric="logloss", random_state=RANDOM_SEED, n_estimators=100, max_depth=5)


def main():
    # The dataset without image features has more labelled products.
    df = load_product_data(with_images=False)
    df_dev, df_test = split_dev_test(df)
    y_dev, y_test = df_dev[TARGET].values, df_test[TARGET].values
    rows = []

    def add_row(name: str, prob: np.ndarray, train_time: float, inference_time: float) -> None:
        metrics = compute_all_metrics(y_test, (prob >= 0.5).astype(int), prob)
        rows.append({"model": name, **metrics, "train_time_s": train_time, "inference_time_s": inference_time})
        print(f"{name:45s} | AUC: {metrics['roc_auc']:.4f} | Fake F1: {metrics['fake_f1']:.4f} | {train_time:.1f}s")

    def evaluate(name: str, model, X_dev: np.ndarray, X_test: np.ndarray, embedding_time: float = 0.0) -> None:
        t0 = time.perf_counter()
        model.fit(X_dev, y_dev)
        t1 = time.perf_counter()
        prob = model.predict_proba(X_test)[:, 1]
        add_row(name, prob, embedding_time + t1 - t0, time.perf_counter() - t1)

    def scaled(features: list[str]) -> tuple[np.ndarray, np.ndarray]:
        scaler = StandardScaler().fit(df_dev[features])
        return scaler.transform(df_dev[features]), scaler.transform(df_test[features])

    tab_dev, tab_test = scaled(REVIEW_FEATURES + NETWORK_FEATURES)
    rev_dev, rev_test = scaled(REVIEW_FEATURES)
    # Standardize before cosine neighbour search; unscaled, w_degree swamps the other features.
    net_dev, net_test = scaled(NETWORK_FEATURES)

    evaluate("Tabular XGBoost (Handcrafted Centrality)", xgb_model(), tab_dev, tab_test)
    catboost = cb.CatBoostClassifier(iterations=150, learning_rate=0.08, depth=5, verbose=0, random_seed=RANDOM_SEED)
    evaluate("Tabular CatBoost (Handcrafted Centrality)", catboost, tab_dev, tab_test)

    knn = KNNNeighborAggregator(n_neighbors=8).fit(net_dev, df_dev["product_ID"].values)
    evaluate(
        "KNN Neighbour Aggregation + XGBoost", xgb_model(),
        np.hstack([tab_dev, knn.transform(net_dev)]), np.hstack([tab_test, knn.transform(net_test)]),
    )

    # The embedding graph holds development products only; a holdout product takes the
    # embedding of its nearest development product.
    neighbors = NearestNeighbors(n_neighbors=6, metric="cosine").fit(net_dev)
    dev_ids = df_dev["product_ID"].tolist()
    graph = nx.from_numpy_array(neighbors.kneighbors_graph(net_dev).toarray())
    graph = nx.relabel_nodes(graph, dict(enumerate(dev_ids)))
    nearest = neighbors.kneighbors(net_test, n_neighbors=1, return_distance=False).ravel()

    def node2vec_embeddings() -> np.ndarray:
        walks = generate_node2vec_walks(graph, num_walks=8, walk_length=15, seed=RANDOM_SEED)
        vectors = train_node2vec_embeddings(walks, dim=16, window_size=3, epochs=4, seed=RANDOM_SEED)
        return np.array([vectors[i] for i in dev_ids])

    def spectral_embeddings() -> np.ndarray:
        return compute_spectral_graph_embeddings(graph, dim=16, nodes=dev_ids).drop(columns="product_ID").to_numpy()

    def evaluate_embedding(name: str, embed) -> None:
        t0 = time.perf_counter()
        vectors = embed()
        elapsed = time.perf_counter() - t0
        evaluate(name, xgb_model(), np.hstack([rev_dev, vectors]), np.hstack([rev_test, vectors[nearest]]), elapsed)

    evaluate_embedding("Genuine Node2Vec (SGNS d=16) + XGBoost", node2vec_embeddings)
    sage = graphsage_holdout_probabilities(df, df_dev, df_test)
    add_row("Genuine Trainable GraphSAGE (Neural GNN)", *sage)
    evaluate_embedding("Spectral Graph Embeddings (d=16) + XGBoost", spectral_embeddings)

    lead = ["model", "accuracy", "fake_f1", "fake_precision", "fake_recall", "roc_auc", "pr_auc", "macro_f1", "train_time_s", "inference_time_s"]
    bench = pd.DataFrame(rows)
    bench = bench[lead + [c for c in bench.columns if c not in lead]]
    bench.to_csv(EXPERIMENT_DIR / "GRAPH_ML_BENCHMARK.csv", index=False)


if __name__ == "__main__":
    main()
