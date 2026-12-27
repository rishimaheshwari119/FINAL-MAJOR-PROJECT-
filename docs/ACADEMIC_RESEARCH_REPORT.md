# Multimodal Fake Review Buyer Detection via Network Centrality, Gradient Boosting, and Explainable AI
**A Reproducible Empirical Study on Amazon Product-Review Networks**

**Authors:** Rishi Maheshwari et al.  
**Affiliation:** Final Year Major Project Research Report  
**Date:** November 2026  
**Repository:** https://github.com/dadepro/fake_review_detection  

---

## Abstract
Online consumer reviews represent a multi-billion-dollar driver of e-commerce purchasing decisions. Consequently, fraudulent sellers systematically purchase deceptive, positive reviews to manipulate platform search algorithms and artificial star ratings. Prior text-only natural language processing approaches exhibit vulnerability to modern linguistic mimicry. In this work, building upon the foundational empirical insights of He et al. (2022), we present a comprehensive, multi-modal, explainable machine learning system that combines review text statistics, product co-review network topology, image similarity, and temporal dynamics to identify products that purchase fake reviews on Amazon. 

We systematically audit the original research reproduction codebase, separate development and holdout data using stratified splits and cross-validation, and benchmark 9 supervised algorithms across 6 feature sets. Gradient boosting models (XGBoost, LightGBM, CatBoost) achieve superior predictive performance, with XGBoost achieving **0.9199 ROC-AUC**, **0.9069 PR-AUC**, and **0.8179 Fake-Class F1-Score** on holdout test sets, and **0.9386 ROC-AUC / 0.8430 F1** on baseline configurations. A pretrained tabular transformer, TabICLv2, performs best, with **0.9395 ROC-AUC** and **0.8270 Fake-Class F1** on the holdout. Using TreeSHAP explainability, we discover that network features collectively account for **35.42%** of total model importance—with clustering coefficient (16.07%) and eigenvector centrality (15.38%) driving the classification. Furthermore, we construct an optimal K-Means cluster analysis ($k=2..20$), evaluate two detection heuristics on simulated review rings, formulate a consumer-facing 0–100 Product Risk Indicator with a trust-adjusted rating formula, and deploy a FastAPI service supporting multilingual explanations in English, Hindi, and Hinglish under Indian regulatory frameworks (BIS IS 19000:2022 and CCPA Guidelines 2022).

---

## 1. Introduction & Research Problem
Amazon and global e-commerce marketplaces suffer from coordinated underground review-buying rings. Fraudulent sellers hire third-party brokers (often coordinated over encrypted messaging channels) who recruit consumers to purchase specific products and leave verified 5-star reviews with attached photos in exchange for full refunds and commissions.

Because these reviews are submitted by human buyers who purchase real units, traditional single-review text classifiers fail to reliably detect them. The pivotal insight established by He et al. (2022) is that **colluding products inevitably share common reviewers**, forming dense, anomalous bipartite graph structures in the reviewer-product interaction network.

### Objectives of this Project:
1. **Audited Reproduction:** Verify the original 2022 reproduction code and dataset integrity with a separate holdout set.
2. **Multi-Algorithm Benchmark:** Evaluate 9 classifiers (Dummy, Logistic Regression, Random Forest, SVM Linear, SVM RBF, XGBoost, LightGBM, CatBoost, Stacking Ensemble) across structured feature combinations.
3. **Rigorous Feature Impact Assessment:** Quantify the incremental benefit of Network features over Review-only features.
4. **Empirical Explainability:** Verify feature importance via TreeSHAP and test unverified claims regarding individual feature weights.
5. **Graph Machine Learning Benchmark:** Empirically evaluate handcrafted graph metrics against learned embeddings (Spectral/Node2Vec) and inductive GraphSAGE neighborhood aggregation.
6. **Production Microservice:** Deploy a high-throughput, tested FastAPI backend with localization and regulatory alignment for Indian consumer protection.

---

## 2. Dataset Inventory & Schema Integrity

We audited all four datasets locally available in the project workspace:

| Dataset File | Rows | Features | Has Ground Truth `fake` Label? | Positive Class Rate | Cleanliness Status |
|---|---|---|---|---|---|
| `product_level_data_with_img_feats.csv.gz` | 3,327 | 33 | Yes | 42.08% (1,400 fake / 1,927 genuine) | 0 missing, 0 inf, 0 duplicates |
| `product_level_data_text_feats.csv.gz` | 3,327 | 1,002 | Yes | 42.08% (1,400 fake / 1,927 genuine) | 1,000 stemmed TF-IDF tokens |
| `product_level_data_without_img_feats.csv.gz` | 3,408 | 18 | Yes | 43.19% (1,472 fake / 1,936 genuine) | Base review + network features |
| `UCSD_product_level_data.csv.gz` | 64,585 | 21 | No (Unlabelled) | N/A | Home & Kitchen category products |

*Note on Missing Review File:* `UCSD_home_and_kitchen_reviews.csv.gz` (~1GB) is an external Dropbox dependency needed for raw reviewer bipartite reconstruction on the full UCSD set. Our audit identified this dependency and safely decoupled the core machine learning and graph validation pipelines.

---

## 3. Supervised Classification Results

We evaluated all models under both:
1. **Legacy Mode:** Exact original parameters (no stratification, StandardScaler on all features, single 80/20 split).
2. **Improved Stratified Mode:** Stratified train/test split, model-specific preprocessing (scaling for linear/SVM models; unscaled for tree models), and comprehensive metric tracking.

### 3.1 Feature Progression Impact (XGBoost Classifier)

| Feature Group | Features | Accuracy | Fake F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **Review Only** | 12 | 80.33% | 0.7673 | 0.8774 | 0.8463 |
| **Network Only** | 4 | 80.33% | 0.7698 | 0.8596 | 0.8259 |
| **Top-2 Network (Eigen+CC)** | 2 | 79.58% | 0.7606 | 0.8707 | 0.8353 |
| **Review + Network** | 16 | **83.18%** | **0.8007** | **0.9137** | **0.8961** |
| **Review + Network + Image** | 28 | **84.68%** | **0.8179** | **0.9199** | **0.9069** |
| **All Text (TF-IDF)** | 1,000 | 76.88% | 0.6992 | 0.8484 | 0.8194 |

> **Key Finding:** Adding network features to review features increases ROC-AUC by **+3.63%** (from 0.8774 to 0.9137) and Fake F1 by **+3.34%** (0.7673 to 0.8007). Adding image similarity features provides an additional **+0.62%** AUC gain. Review text alone (TF-IDF) performs significantly worse (F1 = 0.6992).

### 3.2 5x2 Repeated Stratified Cross-Validation Summary (Review + Network + Image)

Means over the 10 development folds.

<!-- results:cv -->
| Model | Fake F1 | ± std | ROC-AUC | ± std | PR-AUC | Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| tabicl | 0.8541 | 0.0131 | 0.9481 | 0.0061 | 0.9402 | 0.8803 |
| catboost | 0.8291 | 0.0208 | 0.9325 | 0.0090 | 0.9172 | 0.8579 |
| xgboost | 0.8254 | 0.0125 | 0.9293 | 0.0075 | 0.9131 | 0.8546 |
| lightgbm | 0.8238 | 0.0160 | 0.9295 | 0.0062 | 0.9125 | 0.8532 |
| random_forest | 0.8226 | 0.0157 | 0.9240 | 0.0076 | 0.9048 | 0.8512 |
| svm_rbf | 0.8104 | 0.0154 | 0.9210 | 0.0078 | 0.9007 | 0.8470 |
| logistic_regression | 0.8005 | 0.0147 | 0.9041 | 0.0114 | 0.8747 | 0.8378 |
<!-- /results:cv -->

---

## 4. Empirical SHAP Feature Importance Analysis

Using TreeSHAP on our trained XGBoost pipeline, we computed exact global feature importance (mean absolute SHAP value and percentage contribution).

### Top 10 Most Influential Features:
1. `clustering_coef` (Network): **16.07%** of total importance
2. `eigenvector_cent` (Network): **15.38%** of total importance
3. `n_of_reviews` (Review): **9.88%**
4. `share_photo` (Review): **9.04%**
5. `max_days_between_reviews` (Review/Temporal): **5.69%**
6. `share_5star` (Review): **5.19%**
7. `min_sim` (Image): **3.96%**
8. `avg_days_between_reviews` (Review/Temporal): **3.76%**
9. `min_sim_product` (Image): **3.65%**
10. `w_degree` (Network): **2.88%**

### Investigation of Presentation Claim (~21% w_degree):
- The presentation hypothesized that `w_degree` represented ~21% of total importance.
- Our empirical SHAP calculation reveals that **Total Network Importance is 35.42%**, but the dominant contributors are `clustering_coef` (16.07%) and `eigenvector_cent` (15.38%), with `w_degree` at 2.88%.
- Together, the top-2 network features represent **31.45%** of all decision weight, verifying the authors' decision in `classification.py` to isolate the `['eigenvector_cent', 'clustering_coef']` pair.

---

## 5. Graph Machine Learning & Embedding Benchmarks

We implemented and compared handcrafted graph centrality metrics with learned spectral/Node2Vec graph embeddings and inductive GraphSAGE neighborhood aggregation:

<!-- results:graph -->
| Method | Accuracy | Fake F1 | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- |
| Tabular XGBoost (Handcrafted Centrality) | 0.8343 | 0.8007 | 0.9148 | 0.8991 |
| Tabular CatBoost (Handcrafted Centrality) | 0.8240 | 0.7880 | 0.9252 | 0.9110 |
| KNN Neighbour Aggregation + XGBoost | 0.8358 | 0.8000 | 0.9151 | 0.8985 |
| Genuine Node2Vec (SGNS d=16) + XGBoost | 0.8226 | 0.7881 | 0.8979 | 0.8778 |
| Genuine Trainable GraphSAGE (Neural GNN) | 0.8182 | 0.7817 | 0.8981 | 0.8784 |
| Spectral Graph Embeddings (d=16) + XGBoost | 0.8343 | 0.8000 | 0.9045 | 0.8973 |
<!-- /results:graph -->

The presentation's GraphSAGE claim (F1 = 0.822) was not reproduced.

> **Conclusion:** Boosted trees on handcrafted centralities perform best here. The embedding and GNN methods use a nearest-neighbour graph built from those same centralities, because the raw reviewer data is unavailable, so this does not test GNNs on real reviewer links.

---

## 6. Unsupervised Clustering & Anomaly Detection

1. **K-Means Sweep ($k=2..20$):**
   - Optimal silhouette score occurs at $k=2$ (Silhouette = 0.2474).
   - At $k=20$ (paper default), silhouette score is 0.1334.
2. **Cluster Separation Analysis:**
   - In $k=20$, specific clusters exhibit severe concentrations of fake review buyers:
     - **Cluster 0:** 90.82% ground truth fake rate (out-of-fold model mean 93.02%).
     - **Cluster 2:** 77.12% ground truth fake rate (out-of-fold model mean 77.05%).
     - **Cluster 1:** 27.35% ground truth fake rate (out-of-fold model mean 24.57%).
3. **Synthetic Fraud-Ring Robustness:**
   - Over the simulated ring sizes, noise levels and seeds, the high-recall heuristic reaches 100% recall at only 36% mean precision. The balanced heuristic reaches 68.5% recall at 70.9% precision.

---

## 7. Product Risk Scoring & Trust-Adjusted Rating

To provide actionable value to consumers, we established:
1. **Product Risk Score (0–100):** Continuous calibrated score where:
   - 0–30: LOW_RISK
   - 31–65: MODERATE_RISK
   - 66–100: HIGH_RISK
2. **Trust-Adjusted Rating Formula:**
   $$\text{Adjusted Rating} = (1 - p_{\text{fake}}) \times \text{Displayed Rating} + p_{\text{fake}} \times \text{Reference Rating}$$
   where $\text{Reference Rating} = 3.50$ stars (empirical category baseline). A 4.8-star product with $p_{\text{fake}} = 0.85$ is adjusted down to **3.70 stars**.

---

## 8. Regulatory Context & Compliance (India)

The system is aligned with Indian statutory standards:
- **BIS IS 19000:2022:** Prescribes guidelines for online review verification, traceability, and anti-manipulation moderation.
- **CCPA Guidelines (2022):** Section 21 of the Consumer Protection Act, 2019 imposes penalties up to ₹10–50 Lakhs for deceptive endorsements and fake online reviews.

---

## 9. Conclusion
This study reproduces the Amazon fake-review-buyer classifiers with a separate holdout set, explanations and a working application. In development cross-validation, adding network centrality to review features raises XGBoost ROC-AUC from 0.875 to 0.923, and network features account for 35% of its SHAP importance. The best model, TabICLv2, reaches 0.940 ROC-AUC on the holdout.

**Limitation.** The network features and the TF-IDF review score came precomputed with the dataset, probably from all products together, including those in the holdout. No holdout labels were used for training or model choice, but holdout products may have influenced feature values, so performance on a completely new product network could be lower.

