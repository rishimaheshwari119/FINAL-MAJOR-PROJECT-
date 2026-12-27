# Dataset Setup & Feature Specifications

## Fake Review Detection Project
**Processed Dataset Location**: `data/`

---

### Processed Datasets Tracked in Repository

1. **`data/product_level_data_with_img_feats.csv.gz`** (1.5 MB compressed):
   - Canonical 3,327 product dataset with all 28 structured feature dimensions across review text dynamics, bipartite graph centralities, and ResNet image similarities.
   - Ground-truth label: `fake` (1 = Manipulated / Coordinated, 0 = Genuine).
   - Class Distribution:
     - Fake Products (`fake = 1`): **1,400** (42.08%)
     - Genuine Products (`fake = 0`): **1,927** (57.92%)

2. **`data/product_level_data_without_img_feats.csv.gz`**:
   - 16-feature subset excluding image cosine similarity (12 review dynamics + 4 network centralities).

---

### Raw Reviews for the Reviewer Groups Page (Not in the Repository)

The page itself works without these files, because its results are saved in `outputs/experiments/REVIEWER_GROUPS.json`. They are only needed to run the search again (about 75 seconds):

```bash
mkdir -p data/external && cd data/external
curl -O https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz    # 94 MB
curl -O https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz  # 40 MB
cd ../.. && python src/experiments/run_reviewer_groups.py
```

Source: Amazon Reviews 2023, McAuley Lab, UCSD. The saved results replace all reviewer, product and brand names with numbers.

---

### Reference Product IDs for Testing in Product Checker

Scores from the default model, `calibrated_review_network_image_xgboost`. Only products outside the training data show how the model does on unseen products.

| Product ID | Label | Risk score | Tier | In training data |
| :--- | :--- | :--- | :--- | :--- |
| 2168 | fake | 99.6 | High | no |
| 2212 | fake | 95.7 | High | yes |
| 2111 | fake | 92.3 | High | yes |
| 2560 | fake | 86.8 | High | yes |
| 3052 | fake | 53.0 | Moderate | yes |
| 1080 | fake | 77.8 | High | no |
| 918 | fake | 77.6 | High | yes |
| 205 | genuine | 1.3 | Low | yes |
| 1 | genuine | 32.4 | Moderate | no |
| 2 | genuine | 6.3 | Low | yes |
| 1217 | genuine | 30.6 | Moderate | yes |
| 1090 | genuine | 31.1 | Moderate | no |

---

### Feature Breakdown (28 Total Dimensions)

1. **Review Dynamics (12 Features)**:
   `n_of_reviews`, `avg_review_rating`, `avg_days_between_reviews`, `stdev_days_between_reviews`, `max_days_between_reviews`, `min_days_between_reviews`, `share_helpful_reviews`, `share_1star`, `share_5star`, `share_photo`, `std_review_len`, `tfidf_review_body`.

2. **Network Topology (4 Features)**:
   `pagerank`, `w_degree`, `clustering_coef`, `eigenvector_cent`.

3. **Product Image Cosine Similarities (12 Features)**:
   `min_sim`, `max_sim`, `mean_sim`, `std_sim`, `min_sim_review`, `max_sim_review`, `mean_sim_review`, `std_sim_review`, `min_sim_product`, `max_sim_product`, `mean_sim_product`, `std_sim_product`.

