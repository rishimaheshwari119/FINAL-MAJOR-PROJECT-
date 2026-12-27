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
| `POST` | `/predict/product` | Fake probability, risk score (0–100), decision (`FAKE`, `GENUINE` or `REVIEW`) and the effect of every feature. |
| `POST` | `/predict/bulk` | Body `{"csv": "..."}`: scores up to 5,000 products, ranked by risk. Rows with a bad value are listed in `skipped`. |
| `GET` | `/bulk/sample` | A 25-product sample CSV for the bulk check, without labels. |
| `GET` | `/products/{product_id}/votes` | Scores from five algorithms, and how often the same vote was right on the holdout. |
| `GET` | `/features/ranges` | Label, typical value and usual range of each feature. |
| `GET` | `/errors/summary` | The default model's holdout mistakes and how those products differ. |
| `GET` | `/products/{product_id}` | Retrieves verified feature vectors for a specific product ID. Ground-truth training labels are strictly stripped. |
| `GET` | `/products` | Paginated catalog listing of products for the frontend selector. |
| `GET` | `/models/registry` | Returns specification schemas for all 22 registered models. |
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

#### Response Body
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

