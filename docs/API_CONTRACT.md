# API_CONTRACT.md — FastAPI Service Specification (v2.1.0)

## 1. System Overview

The **Fake Review Detection REST API** provides schema-validated inference, continuous risk scoring, Bayesian trust-adjusted rating shrinkage, multilingual explainability (English, Hindi, and Hinglish), and full experimental metrics for product-level fake-review-buyer classification.

- **Base URL**: `http://localhost:8000`
- **Interactive Documentation**: `http://localhost:8000/docs` (Swagger UI) / `http://localhost:8000/redoc`
- **Application Version**: `2.1.0`

### Security & Integrity Guarantees
1. **Model Allowlist**: Only pre-registered, validated model identifiers in `MODEL_REGISTRY` are permitted; arbitrary paths or unauthorized model names return HTTP 400 Bad Request.
2. **Model-Specific Feature Validation**: Payloads are strictly validated against the target model's expected feature schema (`review_only`: 12, `network_only`: 4, `review_network`: 16, `review_network_image`/`tuned`: 28). Incomplete payloads reject with HTTP 422 Unprocessable Content. Zero-filling of missing features is strictly prohibited.
3. **Protected Ground-Truth Labels**: Public product endpoints never expose training/evaluation ground-truth labels (`fake`, `ground_truth_label`) to client consumers.
4. **Reliable Probability Calibration**: Inference models output calibrated probabilities $[0.0, 1.0]$ evaluated via Expected Calibration Error (ECE) and Brier Score.
5. **CORS Whitelist**: Explicitly configured for frontend web dashboards (Next.js, React, Streamlit).

---

## 2. API Endpoints

### 2.1 Health Check
- **Endpoint**: `GET /health`
- **Description**: Verifies service liveness and returns version metadata.
- **Response** (`200 OK`):
  ```json
  {
    "status": "ok",
    "version": "2.1.0",
    "timestamp": "2026-11-02T21:40:00Z"
  }
  ```

---

### 2.2 Model Registry Catalog
- **Endpoint**: `GET /models/registry`
- **Description**: Returns all 22 approved production models, their required feature schemas, feature counts, and descriptions (including calibrated models).
- **Response** (`200 OK`):
  ```json
  [
    {
      "model_name": "calibrated_review_network_image_xgboost",
      "filename": "calibrated_review_network_image_xgboost_pipeline.joblib",
      "feature_group": "review_network_image",
      "required_features_count": 28,
      "required_features": [
        "tfidf_review_body", "n_of_reviews", "avg_review_rating",
        "avg_days_between_reviews", "stdev_days_between_reviews",
        "max_days_between_reviews", "min_days_between_reviews",
        "share_helpful_reviews", "share_1star", "share_5star",
        "share_photo", "std_review_len", "pagerank", "w_degree",
        "clustering_coef", "eigenvector_cent", "min_sim", "max_sim", "mean_sim",
        "std_sim", "min_sim_review", "max_sim_review",
        "mean_sim_review", "std_sim_review", "min_sim_product",
        "max_sim_product", "mean_sim_product", "std_sim_product"
      ],
      "description": "Production calibrated XGBoost pipeline (Isotonic calibration on Development split, 28 multimodal features)."
    },
    {
      "model_name": "review_network_xgboost",
      "filename": "review_network_xgboost_pipeline.joblib",
      "feature_group": "review_network",
      "required_features_count": 16,
      "required_features": [
        "tfidf_review_body", "n_of_reviews", "avg_review_rating",
        "avg_days_between_reviews", "stdev_days_between_reviews",
        "max_days_between_reviews", "min_days_between_reviews",
        "share_helpful_reviews", "share_1star", "share_5star",
        "share_photo", "std_review_len", "pagerank", "w_degree",
        "clustering_coef", "eigenvector_cent"
      ],
      "description": "XGBoost classifier trained on 16 review and network structural features."
    }
  ]
  ```

---

### 2.3 Product Inference & Risk Scoring
- **Endpoint**: `POST /predict/product`
- **Description**: Executes product-level fake-buyer classification, computes calibrated probability, 0–100 risk score, trust-adjusted rating, and multilingual explainability.
- **Request Body**:
  ```json
  {
    "product_ID": 1080,
    "displayed_rating": 3.75,
    "model_name": "calibrated_review_network_image_xgboost",
    "features": {
      "std_review_len": 206.24769137827647,
      "tfidf_review_body": 0.0325386736566663,
      "n_of_reviews": 378.0,
      "avg_review_rating": 3.751322751322751,
      "avg_days_between_reviews": 1.936339522546412,
      "stdev_days_between_reviews": 2.379249920098808,
      "max_days_between_reviews": 15.0,
      "min_days_between_reviews": 0.0,
      "share_helpful_reviews": 0.2486772486772486,
      "share_1star": 0.2566137566137566,
      "share_5star": 0.6031746031746031,
      "share_photo": 0.0714285714285714,
      "pagerank": 0.0004446096496364,
      "eigenvector_cent": 0.0183050043402957,
      "w_degree": 299.0,
      "clustering_coef": 0.315792828685259,
      "min_sim": 0.4629485494029424,
      "max_sim": 0.9181662010959364,
      "mean_sim": 0.629546034394943,
      "std_sim": 0.0697253222687857,
      "min_sim_review": 0.4836759584981674,
      "max_sim_review": 0.8974153447463123,
      "mean_sim_review": 0.6321783324697167,
      "std_sim_review": 0.0567465876702966,
      "min_sim_product": 0.5036181659886779,
      "max_sim_product": 0.8122404265541514,
      "mean_sim_product": 0.621370010215443,
      "std_sim_product": 0.0744753354251921
    }
  }
  ```
- **Response** (`200 OK`):
  `effects` lists every feature, largest first; one is shown here. `p_typical` plus all effects equals `p_fake`.

  ```json
  {
    "product_ID": 1080,
    "model_name": "calibrated_review_network_image_xgboost",
    "model_version": "2.1.0",
    "p_fake": 0.7775,
    "probability_type": "calibrated",
    "calibration_method": "isotonic",
    "is_fake_prediction": true,
    "decision": "FAKE",
    "review_band": [
      0.35,
      0.65
    ],
    "p_typical": 0.2106,
    "effects": [
      {
        "feature": "eigenvector_cent",
        "label": "Closeness to highly connected products",
        "group": "network",
        "value": 0.0183050043402957,
        "typical_value": 0.0034123481706976,
        "effect": 0.36468182997405535
      }
    ],
    "risk_score": 77.75,
    "risk_tier": "HIGH_RISK",
    "trust_adjusted_rating": 3.56,
    "explanation_english": "Fake score 78%, against 21% for a typical product. Raised most by (points): Closeness to highly connected products (+36), Longest gap between reviews (days) (+14), How tightly its linked products connect (+5). Lowered most by (points): Number of reviews (-11), Share of 5-star reviews (-3), Variation in review length (-3).",
    "explanation_hindi": "फेक स्कोर 78%, सामान्य उत्पाद का 21%। स्कोर बढ़ाने वाले कारक (अंक): अत्यधिक जुड़े उत्पादों से निकटता (+36), रिव्यू के बीच सबसे लंबा अंतराल (+14), जुड़े उत्पादों की आपसी सघनता (+5). स्कोर घटाने वाले कारक (अंक): रिव्यू की संख्या (-11), 5-स्टार रिव्यू का अनुपात (-3), रिव्यू की लंबाई में बदलाव (-3).",
    "explanation_hinglish": "Fake score 78% hai, typical product ka 21% hota hai. Score badhane wale factors (points): Closeness to highly connected products (+36), Longest gap between reviews (days) (+14), How tightly its linked products connect (+5). Score ghatane wale factors (points): Number of reviews (-11), Share of 5-star reviews (-3), Variation in review length (-3)."
  }
  ```

#### Strict Risk Scoring Tiers:
- `[0.0, 30.0)`: `"LOW_RISK"`
- `[30.0, 65.0)`: `"MODERATE_RISK"`
- `[65.0, 100.0]`: `"HIGH_RISK"`

---

### 2.3.1 Endpoints built on the prediction
| Endpoint | Returns |
| :--- | :--- |
| `POST /predict/bulk` | `results` ranked by risk, and `skipped` rows. Body: `{"csv": "..."}` with all 28 feature columns, up to 5,000 rows and 5 MB. HTTP 422 if columns are missing. |
| `GET /bulk/sample` | `csv`: 25 holdout products without labels. |
| `GET /products/{product_id}/votes` | `votes` of five models, `fake_votes`, and `same_split_on_holdout`. |
| `GET /features/ranges` | For each feature: `label`, `low` (1st percentile), `typical` (median), `high` (99th percentile). |
| `GET /errors/summary` | `missed_fakes` and `false_alarms`, each with counts, typical differences and examples. |

---

### 2.4 Catalog Product Profiling
- **Endpoint**: `GET /products/{product_id}`
- **Description**: Fetches public risk metrics and behavioral feature values for an indexed catalog product without exposing ground-truth evaluation labels.
- **Response** (`200 OK`):
  ```json
  {
    "product_ID": 1001,
    "displayed_rating": 4.25,
    "risk_score": 14.2,
    "risk_tier": "LOW_RISK",
    "trust_adjusted_rating": 4.18,
    "in_training_data": false,
    "features": {
      "avg_review_rating": 4.25,
      "n_of_reviews": 34.0,
      "w_degree": 3.0,
      "clustering_coef": 0.08
    }
  }
  ```
- **Error Response** (`404 Not Found`): If product ID does not exist in catalog.

---

### 2.5 Dataset Metadata
- **Endpoint**: `GET /datasets/summary`
- **Description**: Returns summary statistics of the labelled evaluation datasets.
- **Response** (`200 OK`):
  ```json
  {
    "labeled_products": 3327,
    "features_count": 28,
    "positive_class_count": 1400,
    "negative_class_count": 1927,
    "fake_prevalence_pct": 42.08,
    "available_feature_groups": [
      "review_features (12)",
      "network_features (4)",
      "image_features (12)",
      "text_tfidf (1000)"
    ]
  }
  ```

---

### 2.6 Model Performance Benchmarks
- **Endpoint**: `GET /models/metrics`
- **Query Parameters**:
  - `model_name` *(optional string)*: Filter by model identifier
  - `feature_group` *(optional string)*: Filter by feature modality
- **Response** (`200 OK`):
  ```json
  [
    {
      "experiment_id": "improved_review_network_image",
      "model": "xgboost",
      "feature_group": "review_network_image",
      "accuracy": 0.8468,
      "fake_f1": 0.8179,
      "roc_auc": 0.9199,
      "pr_auc": 0.9069,
      "cv_fake_f1": 0.8254,
      "brier_score": 0.1155
    }
  ]
  ```

---

### 2.7 Clustering & Topology Summary
- **Endpoint**: `GET /clustering/summary`
- **Description**: Returns diagnostic cluster metrics, silhouette scores across $k=2 \dots 20$, and optimal configuration calculated dynamically without hardcoded defaults.
- **Response** (`200 OK`):
  ```json
  {
    "available_k_values": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    "selected_k": 2,
    "selection_criterion": "max_silhouette",
    "silhouette_score": 0.2474,
    "davies_bouldin_score": 1.5681,
    "calinski_harabasz_score": 590.8807,
    "cluster_count": 2,
    "dataset_identifier": "product_level_data_without_img_feats",
    "result_source": "KMEANS_SWEEP_METRICS.csv",
    "optimal_k": 2,
    "optimal_silhouette": 0.2474,
    "cluster_profiles": [
      {
        "cluster_ID": 0,
        "n_products": 196,
        "share_of_total": 0.0575,
        "ground_truth_fake_prevalence": 0.9082,
        "mean_p_fake_predicted": 0.9302,
        "mean_w_degree": 837.28,
        "mean_clustering_coef": 0.3694
      }
    ]
  }
  ```

---

### 2.8 System Runtime Environment
- **Endpoint**: `GET /system/environment`
- **Description**: Returns runtime Python and library dependencies version information.
- **Response** (`200 OK`):
  ```json
  {
    "python_version": "3.14.6",
    "full_python_version": "3.14.6 (v3.14.6:2e4f0dc0709) [Clang 15.0.0 (clang-1500.3.9.4)]",
    "sklearn_version": "1.9.1",
    "xgboost_version": "3.4.1",
    "catboost_version": "1.2.10",
    "fastapi_version": "0.162.0",
    "platform": "macOS-15.3-arm64-arm-64bit",
    "docker_supported_python": "3.14",
    "host_runtime_status": "verified"
  }
  ```

---

### 2.9 Automated Test Execution Report
- **Endpoint**: `GET /system/test-report`
- **Description**: Returns verified pytest run report from `outputs/test_report.json`.
- **Response** (`200 OK`):
  ```json
  {
    "status": "passed",
    "total_tests": 37,
    "passed": 37,
    "failed": 0,
    "skipped": 0,
    "duration_seconds": 3.49,
    "test_execution_date": "2026-11-03T05:03:59.695517+00:00",
    "environment": "Python 3.14.6 • pytest 9.2.0 • Darwin",
    "test_command": "pytest tests/ -v",
    "tests": [...]
  }
  ```

---

## 3. Error Handling and Status Codes

| Status Code | Description | Payload Example |
|-------------|-------------|-----------------|
| `200 OK` | Successful execution | Desired JSON schema |
| `400 BAD REQUEST` | Disallowed model identifier | `{"detail": "Model 'xyz' is not permitted. Allowed models: [...]"}` |
| `404 NOT FOUND` | Resource or model artifact not found | `{"detail": "Product with ID 999999 not found in catalog."}` |
| `422 UNPROCESSABLE CONTENT` | Missing required features or out-of-range rating | `{"detail": "Incomplete feature set for model 'review_network_xgboost'. Missing 1 required features: ['w_degree']"}` |
| `500 INTERNAL SERVER ERROR` | Model inference or processing error | `{"detail": "Inference error: ..."}` |
