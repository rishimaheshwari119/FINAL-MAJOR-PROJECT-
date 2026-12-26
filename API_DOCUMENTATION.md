# FastAPI Backend API Documentation

## Fake Review Detection Platform
**FastAPI Service Port**: `http://localhost:8000`  
**Interactive Swagger UI**: `http://localhost:8000/docs`  
**OpenAPI Specification**: `http://localhost:8000/openapi.json`

---

### Core Production Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health status, API version, and server timestamp. |
| `POST` | `/predict/product` | Predicts review fraud probability, continuous risk score (0–100), risk tier, and TreeSHAP explainability attributions. |
| `GET` | `/products/{product_id}` | Retrieves verified feature vectors for a specific product ID. Ground-truth training labels are strictly stripped. |
| `GET` | `/products` | Paginated catalog listing of products for the frontend selector. |
| `GET` | `/models/registry` | Returns specification schemas for all 21 registered models. |
| `GET` | `/models/metrics` | Returns empirical benchmark leaderboard records across all evaluated models. |
| `GET` | `/dashboard/overview` | Aggregated dataset summary, best validated model, and feature group progression metrics. |
| `GET` | `/clustering/summary` | Optimal K-Means sweep separation metrics ($k=2..20$). |
| `GET` | `/clustering/details` | Cluster size and ground-truth fake buyer prevalence profiles ($k=2$). |
| `GET` | `/explainability/global` | Global TreeSHAP feature importance rankings and modality breakdown percentages. |
| `GET` | `/network/graph` | Demonstrative bipartite reviewer-product network graph with simulated ring injection. |

---

### Prediction Request & Response Schema

#### `POST /predict/product` Request Body
```json
{
  "product_ID": 1080,
  "displayed_rating": 4.8,
  "model_name": "calibrated_review_network_image_xgboost",
  "features": {
    "avg_review_rating": 4.85,
    "share_5star": 0.88,
    "share_1star": 0.02,
    "w_degree": 650.0,
    "clustering_coef": 0.42,
    "pagerank": 0.00412,
    "eigenvector_cent": 0.0075
  }
}
```

#### Response Body
```json
{
  "product_ID": 1080,
  "model_name": "calibrated_review_network_image_xgboost",
  "model_version": "2.1.0",
  "p_fake": 0.7775,
  "probability_type": "calibrated",
  "calibration_method": "isotonic_regression",
  "is_fake_prediction": true,
  "risk_score": 77.75,
  "risk_tier": "HIGH_RISK",
  "trust_adjusted_rating": 3.79,
  "explanation_english": "Primary factors elevating risk: Reviewer network clustering coefficient is high (0.4200) indicating coordinated co-review behavior."
}
```

