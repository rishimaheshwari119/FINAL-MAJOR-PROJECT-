# MODEL_REGISTRY.md — Production Model Catalog and Architecture Specifications

## 1. Registered Supervised Pipeline Artifacts

All models are serialized as complete scikit-learn `Pipeline` objects located in `outputs/models/` and registered with strict schema validation in `src/api/main.py`.

| Model Identifier | Artifact File | Modality / Feature Group | Feature Count | Algorithm & Primary Hyperparameters | Preprocessing |
|---|---|---|---|---|---|
| `review_only_xgboost` | `review_only_xgboost_pipeline.joblib` | Review Behaviors | 12 | `XGBClassifier(n_estimators=100, max_depth=6, lr=0.1)` | None |
| `review_only_random_forest` | `review_only_random_forest_pipeline.joblib` | Review Behaviors | 12 | `RandomForestClassifier(n_estimators=100, max_depth=40)` | None |
| `review_only_catboost` | `review_only_catboost_pipeline.joblib` | Review Behaviors | 12 | `CatBoostClassifier(iterations=200, lr=0.1)` | None |
| `review_only_stacking` | `review_only_stacking_pipeline.joblib` | Review Behaviors | 12 | `StackingClassifier(LR, RF, SVC, XGB -> Meta LR)` | Conditional |
| `network_only_xgboost` | `network_only_xgboost_pipeline.joblib` | Network Centrality | 4 | `XGBClassifier(n_estimators=100, max_depth=6, lr=0.1)` | None |
| `network_only_random_forest` | `network_only_random_forest_pipeline.joblib` | Network Centrality | 4 | `RandomForestClassifier(n_estimators=100, max_depth=40)` | None |
| `network_only_catboost` | `network_only_catboost_pipeline.joblib` | Network Centrality | 4 | `CatBoostClassifier(iterations=200, lr=0.1)` | None |
| `network_only_stacking` | `network_only_stacking_pipeline.joblib` | Network Centrality | 4 | `StackingClassifier(LR, RF, SVC, XGB -> Meta LR)` | Conditional |
| `review_network_xgboost` | `review_network_xgboost_pipeline.joblib` | Review + Network | 16 | `XGBClassifier(n_estimators=100, max_depth=6, lr=0.1)` | None |
| `review_network_random_forest` | `review_network_random_forest_pipeline.joblib` | Review + Network | 16 | `RandomForestClassifier(n_estimators=100, max_depth=40)` | None |
| `review_network_catboost` | `review_network_catboost_pipeline.joblib` | Review + Network | 16 | `CatBoostClassifier(iterations=200, lr=0.1)` | None |
| `review_network_stacking` | `review_network_stacking_pipeline.joblib` | Review + Network | 16 | `StackingClassifier(LR, RF, SVC, XGB -> Meta LR)` | Conditional |
| `review_network_image_xgboost` | `review_network_image_xgboost_pipeline.joblib` | Multimodal All | 28 | `XGBClassifier(n_estimators=100, max_depth=6, lr=0.1)` | None |
| `review_network_image_random_forest` | `review_network_image_random_forest_pipeline.joblib` | Multimodal All | 28 | `RandomForestClassifier(n_estimators=100, max_depth=40)` | None |
| `review_network_image_catboost` | `review_network_image_catboost_pipeline.joblib` | Multimodal All | 28 | `CatBoostClassifier(iterations=200, lr=0.1)` | None |
| `review_network_image_stacking` | `review_network_image_stacking_pipeline.joblib` | Multimodal All | 28 | `StackingClassifier(LR, RF, SVC, XGB -> Meta LR)` | Conditional |
| `review_network_image_tabicl` | `review_network_image_tabicl_pipeline.joblib` | Multimodal All | 28 | `TabICLWorkerClassifier` (TabICLv2, default settings) | None |
| `tuned_xgboost` | `tuned_xgboost_pipeline.joblib` | Multimodal All | 28 | `XGBClassifier(Optuna-tuned: depth, lr, subsample, colsample)` | None |
| `tuned_random_forest` | `tuned_random_forest_pipeline.joblib` | Multimodal All | 28 | `RandomForestClassifier(Optuna-tuned: estimators, depth, leaf)` | None |
| `tuned_lightgbm` | `tuned_lightgbm_pipeline.joblib` | Multimodal All | 28 | `LGBMClassifier(Optuna-tuned: num_leaves, max_depth, lr)` | None |
| `calibrated_review_network_image_xgboost` | `calibrated_review_network_image_xgboost_pipeline.joblib` | Multimodal All | 28 | `CalibratedClassifierCV(XGBClassifier, method='isotonic', cv=5)` | None |
| `calibrated_review_network_xgboost` | `calibrated_review_network_xgboost_pipeline.joblib` | Review + Network | 16 | `CalibratedClassifierCV(XGBClassifier, method='isotonic', cv=5)` | None |

### Holdout metrics ($N=666$)
Measured by scoring each saved model file.

<!-- results:saved_models -->
| Model | Feature count | Accuracy | Fake F1 | ROC-AUC | PR-AUC | Brier | ECE (10-bin) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| review_only_xgboost | 12 | 0.8033 | 0.7673 | 0.8774 | 0.8463 | 0.1392 | 0.0439 |
| review_only_random_forest | 12 | 0.7958 | 0.7509 | 0.8703 | 0.8314 | 0.1451 | 0.0656 |
| review_only_catboost | 12 | 0.8033 | 0.7587 | 0.8779 | 0.8465 | 0.1378 | 0.0276 |
| review_only_stacking | 12 | 0.7988 | 0.7581 | 0.8778 | 0.8494 | 0.1400 | 0.0449 |
| network_only_xgboost | 4 | 0.8033 | 0.7698 | 0.8596 | 0.8259 | 0.1491 | 0.0721 |
| network_only_random_forest | 4 | 0.8018 | 0.7684 | 0.8646 | 0.8201 | 0.1469 | 0.0566 |
| network_only_catboost | 4 | 0.8063 | 0.7749 | 0.8671 | 0.8326 | 0.1450 | 0.0779 |
| network_only_stacking | 4 | 0.8138 | 0.7817 | 0.8705 | 0.8246 | 0.1427 | 0.0545 |
| review_network_xgboost | 16 | 0.8318 | 0.8007 | 0.9137 | 0.8961 | 0.1207 | 0.0600 |
| review_network_random_forest | 16 | 0.8333 | 0.8028 | 0.9109 | 0.8838 | 0.1174 | 0.0217 |
| review_network_catboost | 16 | 0.8363 | 0.8022 | 0.9194 | 0.9011 | 0.1150 | 0.0500 |
| review_network_stacking | 16 | 0.8378 | 0.8071 | 0.9151 | 0.8852 | 0.1179 | 0.0398 |
| review_network_image_xgboost | 28 | 0.8468 | 0.8179 | 0.9199 | 0.9069 | 0.1155 | 0.0592 |
| review_network_image_random_forest | 28 | 0.8288 | 0.7979 | 0.9115 | 0.8878 | 0.1176 | 0.0506 |
| review_network_image_catboost | 28 | 0.8423 | 0.8128 | 0.9208 | 0.9030 | 0.1119 | 0.0484 |
| review_network_image_stacking | 28 | 0.8393 | 0.8072 | 0.9173 | 0.8940 | 0.1173 | 0.0553 |
| review_network_image_tabicl | 28 | 0.8574 | 0.8270 | 0.9395 | 0.9262 | 0.0965 | 0.0357 |
| tuned_xgboost | 28 | 0.8348 | 0.8043 | 0.9154 | 0.9025 | 0.1244 | 0.1003 |
| tuned_random_forest | 28 | 0.8333 | 0.8042 | 0.9131 | 0.8826 | 0.1162 | 0.0431 |
| tuned_lightgbm | 28 | 0.8423 | 0.8128 | 0.9220 | 0.9073 | 0.1116 | 0.0446 |
| calibrated_review_network_image_xgboost | 28 | 0.8453 | 0.8110 | 0.9241 | 0.9078 | 0.1063 | 0.0311 |
| calibrated_review_network_xgboost | 16 | 0.8363 | 0.8029 | 0.9194 | 0.9032 | 0.1118 | 0.0349 |
<!-- /results:saved_models -->

---

## 2. Graph Neural Networks & Representation Learning

Implemented in `src/graph/gnn_models.py` and benchmarked in `outputs/experiments/GRAPH_ML_BENCHMARK.csv`:

### 2.1 TrainableGraphSAGE
- **Architecture**: Genuine 2-layer Graph Neural Network with analytical backpropagation and Adam optimizer.
- **Aggregation**: Mean neighborhood aggregator with self-connection weight matrix:
  $$h_v^{(l)} = \sigma\left(W_1^{(l)} h_v^{(l-1)} + W_2^{(l)} \cdot \text{MEAN}_{u \in \mathcal{N}(v)}(h_u^{(l-1)})\right)$$
- **Loss**: Binary Cross-Entropy (BCE) with Sigmoid activation.
- **Evaluation**: Inductive vs Transductive node classification benchmarks.

### 2.2 Node2Vec Embeddings
- **Architecture**: Second-order biased random walks ($p=1.0, q=1.0$) followed by Skip-Gram Negative Sampling (SGNS).
- **Optimization**: Numerical gradient descent optimizing pairwise co-occurrence likelihood.
- **Downstream**: Embeddings fed into downstream classifiers.

### 2.3 KNNNeighborAggregator
- **Architecture**: Feature aggregation over nearest neighbours in network-feature space:
  $$s(u, v) = \frac{1}{1 + d(u, v)}$$
- **Guarantee**: Fit strictly on development split; test nodes aggregated strictly from training neighbors to prevent data leakage.

---

## 3. Probability Calibration Architecture

Implemented in `src/evaluation/risk_score.py`:

- **Platt Scaling**: Logistic Sigmoid calibration fitted via `CalibratedClassifierCV(method='sigmoid', cv=5)` on development set.
- **Isotonic Regression**: Non-parametric piecewise monotonic calibration fitted via `CalibratedClassifierCV(method='isotonic', cv=5)`.
- **Diagnostics**:
  - Expected Calibration Error (ECE) across 10 uniform probability bins:
    $$\text{ECE} = \sum_{b=1}^{B} \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|$$
  - Brier Score Loss: $\text{BS} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2$.

---

## 4. Unsupervised Clustering & Anomaly Profiling

Implemented in `src/experiments/run_clustering_and_robustness.py`:

- **K-Means Sweep ($k=2 \dots 20$)**: Evaluates Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.
- **Suspicious Reviewer Rings**: 100 scenario permutations evaluating Recall, Precision, False Positive Rate (FPR), and Specificity.
- **Cluster Profiles**: Output to `outputs/experiments/CLUSTER_PROFILES_K2.csv` and `CLUSTER_PROFILES_K20.csv`.
