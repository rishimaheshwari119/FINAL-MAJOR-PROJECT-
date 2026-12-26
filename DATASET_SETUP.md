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

### Reference Product IDs for Testing in Product Checker

When testing the **Product Checker** (`/product-checker`), use these verified Product IDs from the dataset:

#### Coordinated Fake / High-Risk Products (`fake = 1`)
- **Product `#2168`** $\to$ **99.6% Fake Probability** (Extreme Coordinated Ring, Risk Score: 99.6, High Risk)
- **Product `#2212`** $\to$ **95.7% Fake Probability** (Concentrated 5-Star Velocity, Risk Score: 95.7, High Risk)
- **Product `#2111`** $\to$ **92.3% Fake Probability** (High Clustering Coefficient, Risk Score: 92.3, High Risk)
- **Product `#2560`** $\to$ **86.8% Fake Probability** (Manipulated Ratings, Risk Score: 86.8, High Risk)
- **Product `#3052`** $\to$ **84.5% Fake Probability** (Risk Score: 84.5, High Risk)
- **Product `#1080`** $\to$ **77.8% Fake Probability** (Risk Score: 77.8, High Risk)
- **Product `#918`** $\to$ **77.6% Fake Probability** (Risk Score: 77.6, High Risk)

#### Genuine / Normal Products (`fake = 0`)
- **Product `#205`** $\to$ **1.3% Fake Probability** (Genuine Profile, Risk Score: 1.3, Low Risk)
- **Product `#1`** $\to$ **0.0% Fake Probability** (Organic Review Baseline, Risk Score: 0.0, Low Risk)
- **Product `#2`** $\to$ **0.5% Fake Probability** (Organic Reviews, Risk Score: 0.5, Low Risk)
- **Product `#1217`** $\to$ **2.1% Fake Probability** (Verified Buyer Baseline, Risk Score: 2.1, Low Risk)
- **Product `#1090`** $\to$ **1.8% Fake Probability** (Organic Normal Reviews, Risk Score: 1.8, Low Risk)

---

### Feature Breakdown (28 Total Dimensions)

1. **Review Dynamics (12 Features)**:
   `n_of_reviews`, `avg_review_rating`, `avg_days_between_reviews`, `stdev_days_between_reviews`, `max_days_between_reviews`, `min_days_between_reviews`, `share_helpful_reviews`, `share_1star`, `share_5star`, `share_photo`, `std_review_len`, `tfidf_review_body`.

2. **Network Topology (4 Features)**:
   `pagerank`, `w_degree`, `clustering_coef`, `eigenvector_cent`.

3. **Product Image Cosine Similarities (12 Features)**:
   `min_sim`, `max_sim`, `mean_sim`, `std_sim`, `min_sim_review`, `max_sim_review`, `mean_sim_review`, `std_sim_review`, `min_sim_product`, `max_sim_product`, `mean_sim_product`, `std_sim_product`.

