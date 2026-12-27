# Fake Review Detection Using Machine Learning and Network Analysis

> Final Year Major Project • Academic Engineering Release  
> Based on and extending: *"Detecting Fake Review Buyers Using Network Structure: Direct Evidence from Amazon"* (He et al., 2022).  
> **Target Repository**: [https://github.com/rishimaheshwari119/FINAL-MAJOR-PROJECT-](https://github.com/rishimaheshwari119/FINAL-MAJOR-PROJECT-)  
> **Report**: *Unveiling and Analyzing Extremist Cohorts in Online Project Feedback* ([PDF](docs/report/Major_Project_Report.pdf)) • **Research paper**: [PDF](docs/report/Research_Paper.pdf) (not yet submitted)  

---

## 1. Project Overview
This project presents an end-to-end Machine Learning, Graph Analytics, and Explainable AI system designed to identify **products whose sellers actively purchase fraudulent reviews** on e-commerce platforms like Amazon. Unlike conventional review-level classifiers that label individual review text in isolation, this system classifies entities at the **product level** by fusing behavioral review statistics, reviewer-product network topology, and product image similarity embeddings. The platform delivers a FastAPI REST service paired with a modern React 18 / TypeScript interactive analytical web dashboard.

---

## 2. Problem Statement
Online product reviews heavily dictate consumer purchasing choices and search ranking algorithms. Unscrupulous sellers exploit this dynamic by commissioning fake positive reviews through coordinated incentivized buyer groups (e.g., private messaging rings, PayPal refund schemes). Standard text-based NLP filters struggle against this practice because paid reviewers write natural-sounding, verified-purchase reviews. Detecting organized fake review manipulation requires modeling the **structural network relations** between reviewers and products alongside behavioral velocity metrics and product imagery.

---

## 3. Project Objectives
1. **Product-Level Classification**: Predict the probability $p(\text{fake buyer} \mid \mathbf{x})$ that an e-commerce product is associated with organized fake-review acquisition.
2. **Network Structure Integration**: Construct reviewer-product bipartite graphs and projected co-review networks to compute structural centralities (PageRank, Degree, Clustering Coefficient, Eigenvector Centrality).
3. **Multimodal Fusion**: Systematically benchmark feature modality progression: Review-Only $\to$ Network-Only $\to$ Review+Network $\to$ Multimodal (Review + Network + Image Embeddings).
4. **Fair Evaluation**: Choose models by 5-fold cross-validation, repeated twice, on an 80% development split ($N=2,661$), and report their scores on a separate 20% holdout split ($N=666$).
5. **Calibrated Risk Scoring & Explainability**: Implement Isotonic probability calibration, a bounded 0–100 Continuous Risk Score, Bayesian trust-adjusted star ratings, and multilingual Shapley explanations (English, Hindi, and Hinglish).
6. **Full-Stack Deployment**: Deliver a secured FastAPI backend and an interactive 10-page React dashboard featuring interactive React Flow bipartite network exploration.

---

## 4. Technologies Used
- **Backend & ML**: Python 3.14, FastAPI, Uvicorn, Scikit-learn, XGBoost, CatBoost, LightGBM, TabICLv2 (PyTorch), NetworkX, SHAP, Joblib, NumPy, Pandas.
- **Frontend & UI**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, React Flow (`@xyflow/react`), TanStack Query, React Router DOM, Lucide Icons.
- **Testing & QA**: Pytest, Vitest, Testing Library (`@testing-library/react`), Headless Chromium.
- **Containerization**: Docker, Docker Compose.

---

## 5. System Architecture
```mermaid
flowchart TD
    subgraph Data Layer
        A[Amazon Product Catalog] --> B[Feature Extraction Pipeline]
        B --> C1[12 Review Dynamics Features]
        B --> C2[4 Graph Centrality Features]
        B --> C3[12 Image Cosine Similarities]
    end

    subgraph Modeling & Calibration
        C1 & C2 & C3 --> D[Multimodal Vector X: 28 dims]
        D --> E[Supervised Ensemble Classifiers]
        E -->|Raw Logits| F[Isotonic Probability Calibration]
        F --> G[Calibrated Probability p_fake]
    end

    subgraph Scoring & Explainability
        G --> H1[0-100 Product Risk Score]
        G --> H2[Bayesian Trust-Adjusted Rating]
        G --> H3[Multilingual Shapley Explainer]
    end

    subgraph Presentation Layer
        H1 & H2 & H3 --> I[FastAPI REST Backend: Port 8000]
        I --> J[React 18 / TypeScript Web Dashboard: Port 5173]
    end
```

---

## 6. Machine-Learning Methodology
- **Split**: Stratified 80% development set ($N=2,661$) and 20% holdout test set ($N=666$). Scalers and models are fitted on training rows only, and no holdout labels are used for training or for choosing a model.
- **Known limit**: The network features and the TF-IDF review score came precomputed with the dataset, probably from all products together. Holdout products may therefore have influenced feature values, so scores on a completely new product network could be lower.
- **Dev-Only Model Tuning**: All hyperparameter optimization (Optuna Bayesian search) and probability calibration candidate selections are strictly confined within the 80% Dev split.
- **Ensemble Algorithms**: Evaluated XGBoost, LightGBM, CatBoost, Random Forest, Logistic Regression, Support Vector Machines, Stacking Ensembles, and TabICLv2 (a pretrained tabular transformer).
- **Decision Metric**: Optimized on Minority Class F1-Score (**Fake F1**) and Area Under ROC (**ROC-AUC**).

---

## 7. Dataset Description
- **Catalog Size**: 3,327 labeled Amazon products.
- **Class Balance**: 1,400 positive products (42.08% labelled fake-review buyers) and 1,927 genuine products (57.92%).
- **Verification**: Zero missing values across all 28 structured feature dimensions.
- **Privacy & Protection**: Public API endpoints sanitize and strip ground-truth training labels (`TARGET`) to prevent evaluation leakage.

---

## 8. Feature Engineering
The feature vector consists of 28 engineered dimensions across three modalities:
1. **Review Dynamics (12 features)**: `n_of_reviews`, `avg_review_rating`, `avg_days_between_reviews`, `stdev_days_between_reviews`, `max_days_between_reviews`, `min_days_between_reviews`, `share_helpful_reviews`, `share_1star`, `share_5star`, `share_photo`, `std_review_len`, `tfidf_review_body`.
2. **Network Centrality (4 features)**: `pagerank`, `w_degree`, `clustering_coef`, `eigenvector_cent`.
3. **Product Image Similarity (12 features)**: ResNet cosine similarity distributions (min, max, mean and standard deviation, computed over all images, review images and product images).

---

## 9. Reviewer-Product Network Analysis
Reviewer interactions are represented as a bipartite graph $B = (U, V, E)$, where $U$ is the set of reviewers, $V$ is the set of products, and edge $(u, v) \in E$ denotes a review.
- **Bipartite Projection**: Projected co-review product graphs weight edges by shared reviewer counts.
- **Graph Metrics**: Coordinated fraud rings produce abnormally dense localized subgraphs, yielding high weighted degree and anomalous clustering coefficients.

---

## 10. Graph-Learning Approaches
We compared handcrafted centralities with graph embeddings and a neural GNN on the 20% holdout of the 3,408-product dataset ($N=682$):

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

The embedding and GNN methods run on a 6-nearest-neighbour graph over the standardized network features. That graph links products with *similar centralities*. It is not the reviewer co-review graph, which needs the raw review file that is not available here, so these results do not show how a GNN would perform on real reviewer links.

---

### Extremist Reviewer Groups
The *Reviewer Groups* page shows groups of people who gave extreme ratings to the same products. `src/graph/reviewer_groups.py` finds them in 693,929 public Amazon beauty reviews by 631,986 people:

1. **Link** two people who reviewed at least 3 of the same products, and split the network into communities with the Leiden algorithm (Constant Potts Model). Unlike Louvain, Leiden guarantees that every community is connected inside.
2. **Score** each group of 3 or more from 0 to 100, as the average of four shares: 5- or 1-star ratings, reviews within 14 days of another member's, member-product pairs that have a review, and members' reviews that go to the shared products.
3. **Flag** a group at a score of 70, or if a quarter of its reviews copy another member's text.

It finds 50 groups (300 people) and flags 9 of them (48 people). The groups it does not flag almost never have verified purchases and look like members of an official free-product programme. There are no labels for real paid groups, so the method was tested with 120 made-up groups per level of disguise: it flags 100% without disguise, 97% at 25%, 68% at 50% and 11% at 75%. When all reviews are dealt out at random, no group is flagged. A flag is a reason to look closer, not proof of payment.

## 11. Clustering & Unsupervised Anomaly Detection
- **K-Means Sweep ($k=2 \dots 20$)**: Mathematical cluster separation reaches its global peak at $k=2$ with a Silhouette score of **0.2474** (Davies-Bouldin: **1.5681**, Calinski-Harabasz: **590.88**).
- **Cluster Profiles** ($N=3,408$): At $k=2$, Cluster 1 (655 products) has a much higher mean co-review degree (659.2 versus 74.0) and a **79.24% ground-truth fake prevalence**, versus 34.62% in Cluster 0 (2,753 products).
- **Integrity**: Hardcoded clustering defaults have been eliminated from the backend; metrics are dynamically derived from saved sweep matrices.

---

## 12. SHAP Explainability & Multilingual Attribution
- **Global Decision Weight**: TreeSHAP attributions reveal that network structural features constitute **35.42%** of the model's total decision weight, led by `clustering_coef` (16.07%) and `eigenvector_cent` (15.38%). Review dynamics account for **41.98%**, and image similarity features account for **22.61%**.
- **Multilingual Local Explanations**: The API provides real-time natural language explanations for every product prediction in three languages:
  - **English**: Structured attribution sentences.
  - **Hindi (हिंदी)**: Native Devanagari explanations.
  - **Hinglish**: Romanized colloquial Hindi popular among Indian consumers.

---

## 13. Risk Scoring & Trust-Adjusted Ratings
- **Continuous Fraud Risk Score (0–100)**:
  $$\text{Risk Score} = 100 \times p_{\text{fake}}$$
  where $p_{\text{fake}}$ is the selected model's probability (calibrated for the default model).
- **Risk Tiers**:
  - `LOW` (Score < 30): Minimal indication of artificial review manipulation.
  - `MODERATE` (Score 30–64): Suspicious review velocity or elevated co-review clustering.
  - `HIGH` (Score $\ge$ 65): Strong statistical probability of coordinated fake review purchasing.
- **Trust-Adjusted Rating**: Bayesian shrinkage heuristic penalizing products with high fraud probability:
  $$R_{\text{adjusted}} = (1 - p_{\text{calibrated}}) \cdot R_{\text{observed}} + p_{\text{calibrated}} \cdot 3.50$$

---

## 14. FastAPI Production Backend
- **Port**: `http://localhost:8000` (Swagger UI at `/docs`)
- **Key Routes**:
  - `GET /health`: Service health and timestamp.
  - `POST /predict/product`: Schema-validated inference returning risk score, tier, and SHAP.
  - `GET /products/{id}`: Consumer product profile (ground-truth labels stripped).
  - `GET /products`: Paginated catalog.
  - `GET /models/registry`: Specifications for all 22 registered models.
  - `GET /models/metrics`: Research leaderboard benchmarks.
  - `GET /dashboard/overview`: Dynamic KPI metrics for the web landing view.
  - `GET /clustering/summary`: Dynamic K-Means sweep optimization summary.
  - `GET /network/summary`: Graph ML benchmark comparisons.
  - `GET /network/graph`: Interactive demonstration bipartite graph generator.
  - `GET /system/environment`: Live Python and library versions.
  - `GET /system/test-report`: Live verified automated test results.

---

## 15. React Frontend Architecture
The web client is built with React 18, TypeScript, Vite, and Tailwind CSS with a clean, academic student-developer interface:
1. **Overview Dashboard** (`/dashboard`): Landing overview with real-time empirical KPIs, class distributions, and feature progression charts.
2. **Product Checker** (`/product-checker`): Score one product with any model, see which features pushed the score up or down, move what-if sliders, and let five models vote. Scores too close to 50% are marked "Needs human review".
   - **Compare Products** (`/compare-products`): Two products side by side, with the features that explain the gap between their scores.
   - **Bulk Check** (`/bulk-check`): Upload a CSV and get the products back ranked by risk.
   - **Model Mistakes** (`/model-mistakes`): Every kind of holdout error, how those products differ, and the most confident wrong answers.
3. **Model Comparison** (`/model-comparison`): Benchmark leaderboard comparing classifiers across accuracy, precision, recall, fake-class F1, ROC-AUC, PR-AUC, MCC and Brier score with 3 filters (Algorithm, Feature Group, Protocol), F1 bar chart, and CSV export.
4. **Network Analysis** (`/network-analysis`): Interactive bipartite graph visualization distinguishing reviewer and product nodes, node inspector, PageRank, weighted degree, clustering coefficient, and eigenvector centrality.
5. **Clustering & Explainability** (`/clustering-explainability`): Two simple tabs unifying unsupervised K-Means sweep analysis (optimal $k=2$, silhouette score, cluster size profiles) and TreeSHAP global feature attributions across review, network, and image modalities.
6. **Reports & Exports** (`/reports`): Academic PDF report generator using `jsPDF` and `jspdf-autotable` producing genuine selectable-text PDF audit reports (Product Prediction Report, Model Comparison Report, Project Summary Report) along with CSV and JSON data exports.

---

## 16. Project Directory Structure
```
MAJOR-PROJECT/
├── src/                         # Python ML & Backend Core
│   ├── api/                     # FastAPI application (main.py)
│   ├── data/                    # Dataset loaders and validation schemas
│   ├── evaluation/              # Metrics, risk scoring, explanations, human-review rule
│   ├── experiments/             # Experiment runners (Supervised, GNN, Optuna)
│   ├── features/                # Temporal, text, image, and network extractors
│   ├── graph/                   # GraphSAGE, Node2Vec, synthetic fraud rings
│   └── models/                  # Pipeline builders, classifiers, tuning
├── frontend/                    # React 18 + TypeScript Web Application
│   ├── src/                     # Components, pages, hooks, services, types
│   ├── src/test/                # Vitest unit and integration test suites
│   ├── package.json             # NPM package manifest
│   └── vite.config.ts           # Vite build configuration
├── tests/                       # Pytest Test Suite (81 automated tests)
│   ├── test_results.py          # Published numbers match code and data
│   ├── test_api.py              # HTTP endpoint validation tests
│   └── test_pipeline.py         # Leakage, GNN, Node2Vec, and calibration tests
├── outputs/                     # Empirical Artifacts
│   ├── models/                  # 22 serialized joblib model pipelines
│   ├── experiments/             # Benchmark CSVs, registries, and sweep metrics
│   ├── figures/                 # SHAP summary plots
│   ├── screenshots/             # 6 application screenshots
│   └── test_report.json         # Automated verified test report artifact
├── docs/                        # Architecture, API contracts, model registry docs, research papers used
├── scripts/                     # Verification and test generation scripts
├── data/                        # Reference structured product datasets
├── start_application.sh         # One-command full-stack launcher
├── requirements.txt             # Pinned Python dependencies
├── Dockerfile                   # API container definition
├── docker-compose.yml           # Runs the API container
└── README.md                    # Root project documentation
```

---

## 17. Installation Instructions

### Prerequisites
- Python 3.13 or 3.14, except 3.14.1 (a NetworkX restriction)
- Node.js v18+ and npm v9+

### Backend Setup
```bash
# Clone the repository
git clone https://github.com/rishimaheshwari119/FINAL-MAJOR-PROJECT-.git
cd FINAL-MAJOR-PROJECT-

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

On Windows (PowerShell), run this in the project folder instead:
```powershell
py -3.14 -m venv venv
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install -r requirements.txt
```
The saved models only work with the library versions in `requirements.txt`, so do not install the libraries separately.

### Frontend Setup
```bash
cd frontend
npm install
cd ..
```

---

## 18. Backend Startup
```bash
source venv/bin/activate
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
On Windows: `venv\Scripts\python -m uvicorn src.api.main:app --port 8000`

If a page says that the backend failed, the message names the cause. The usual one is a wrong library version.

API endpoints will be live at `http://localhost:8000` with interactive Swagger docs at `http://localhost:8000/docs`.

---

## 19. Frontend Startup
```bash
cd frontend
npm run dev
```
The React analytics dashboard will be accessible at `http://localhost:5173`.

*(Alternatively, launch both services simultaneously using the unified launcher:)*
```bash
chmod +x start_application.sh
./start_application.sh
```

---

## 20. Running Tests

### Backend Test Suite (81 Tests)
```bash
# Run pytest programmatically and generate verified test_report.json artifact:
python scripts/generate_test_report.py

# Or run pytest directly:
pytest tests/ -v
```

### Frontend Test Suite (24 Tests Across 6 Files)
```bash
cd frontend
npm test -- --run
```

### Production Build Verification
```bash
cd frontend
npm run build
```

### Model Registry Integrity Check (22 Models)
```bash
PYTHONPATH=. python scripts/verify_model_registry.py
```

---

## 21. Model Artifacts and Dataset Setup
- **Trained Models**: All 22 serialized pipelines are tracked in `outputs/models/`. The TabICLv2 file holds only its training rows; its pretrained weights (110 MB, BSD-3 license) download from Hugging Face (`jingang/TabICL`) on first use and are then cached.
- **Core Dataset**: Bundled at `data/product_level_data_with_img_feats.csv.gz` (3,327 products, 28 features).
- **External Raw Datasets**: The 1 GB raw UCSD Amazon reviewer interaction archive is intentionally excluded from Git. For full raw graph reconstruction, see instructions in `docs/DATASET_SETUP.md`.

---

## 22. Screenshots
Screenshots of the original 6 application pages (taken before Reviewer Groups, Compare Products, Bulk Check and Model Mistakes were added):

| Page | Preview |
| :--- | :--- |
| **Dashboard** | ![Dashboard](outputs/screenshots/01_dashboard.png) |
| **Product Checker** | ![Product Checker](outputs/screenshots/02_product_checker.png) |
| **Model Comparison** | ![Model Comparison](outputs/screenshots/03_model_comparison.png) |
| **Network Analysis** | ![Network Analysis](outputs/screenshots/04_network_analysis.png) |
| **Clustering & Explainability** | ![Clustering & Explainability](outputs/screenshots/05_clustering_explainability.png) |
| **Reports & Exports** | ![Reports & Exports](outputs/screenshots/06_reports_exports.png) |

---

## 23. Results and Empirical Evaluation

Models are ranked by Fake F1 in 5-fold cross-validation, repeated twice, on the development set. The holdout ($N=666$) columns report how each model then scored on unseen products and are not used for choosing.

<!-- results:models -->
| Model | Features | Dev CV Fake F1 | Accuracy | Fake F1 | ROC-AUC | PR-AUC | Brier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| tabicl | review_network_image | 0.8541 | 0.8574 | 0.8270 | 0.9395 | 0.9262 | 0.0965 |
| tabicl | review_network | 0.8448 | 0.8468 | 0.8159 | 0.9328 | 0.9191 | 0.1039 |
| catboost | review_network_image | 0.8291 | 0.8423 | 0.8128 | 0.9208 | 0.9030 | 0.1119 |
| xgboost | review_network_image | 0.8254 | 0.8468 | 0.8179 | 0.9199 | 0.9069 | 0.1155 |
| lightgbm | review_network_image | 0.8238 | 0.8483 | 0.8193 | 0.9191 | 0.9053 | 0.1149 |
| xgboost | review_network | 0.8229 | 0.8318 | 0.8007 | 0.9137 | 0.8961 | 0.1207 |
| catboost | review_network | 0.8228 | 0.8363 | 0.8022 | 0.9194 | 0.9011 | 0.1150 |
| random_forest | review_network_image | 0.8226 | 0.8288 | 0.7979 | 0.9115 | 0.8878 | 0.1176 |
| lightgbm | review_network | 0.8214 | 0.8318 | 0.8014 | 0.9112 | 0.8928 | 0.1235 |
| random_forest | review_network | 0.8151 | 0.8333 | 0.8028 | 0.9109 | 0.8838 | 0.1174 |
| svm_rbf | review_network_image | 0.8104 | 0.8258 | 0.7844 | 0.9031 | 0.8801 | 0.1240 |
| logistic_regression | review_network_image | 0.8005 | 0.8198 | 0.7794 | 0.8865 | 0.8450 | 0.1338 |
| svm_rbf | review_network | 0.7993 | 0.8228 | 0.7862 | 0.8939 | 0.8611 | 0.1289 |
| tabicl | review_only | 0.7832 | 0.8078 | 0.7603 | 0.8933 | 0.8690 | 0.1307 |
| logistic_regression | review_network | 0.7812 | 0.7928 | 0.7444 | 0.8649 | 0.8246 | 0.1458 |
| catboost | review_only | 0.7538 | 0.8033 | 0.7587 | 0.8779 | 0.8465 | 0.1378 |
| lightgbm | review_only | 0.7522 | 0.7928 | 0.7544 | 0.8724 | 0.8406 | 0.1456 |
| xgboost | review_only | 0.7513 | 0.8033 | 0.7673 | 0.8774 | 0.8463 | 0.1392 |
| random_forest | review_only | 0.7431 | 0.7958 | 0.7509 | 0.8703 | 0.8314 | 0.1451 |
| svm_rbf | review_only | 0.7302 | 0.7748 | 0.7159 | 0.8468 | 0.8228 | 0.1555 |
| logistic_regression | review_only | 0.7247 | 0.7718 | 0.7008 | 0.8259 | 0.7786 | 0.1681 |
<!-- /results:models -->

With 666 holdout products, a Fake F1 near 0.82 has a 95% bootstrap interval of roughly 0.78 to 0.85, so the small differences between the three boosting models are not meaningful.

**TabICLv2** ([Qu et al., 2026](https://arxiv.org/abs/2602.11139)) is a transformer pretrained on synthetic tables. It is used with default settings and no training or tuning on this data: the labelled development rows are given as context. With all 28 features it beats CatBoost on ROC-AUC in all 10 development folds, by 0.0155 on average (95% interval 0.010 to 0.021, corrected paired t-test). On the holdout its ROC-AUC is 0.0187 higher (95% bootstrap interval 0.010 to 0.029). The holdout Fake F1 gain of 0.014 is within noise (−0.009 to 0.038).

The Product Checker still defaults to calibrated XGBoost, because TabICLv2 takes about 4 seconds per prediction (10 for the first).

In development cross-validation, XGBoost Fake F1 rises from 0.751 (review only) to 0.823 with network features and 0.825 with image features.

### Probability Calibration (XGBoost, 28 features, holdout)
<!-- results:calibration -->
| Method | Brier | ECE (10-bin) | ROC-AUC | Fake F1 |
| :--- | :--- | :--- | :--- | :--- |
| Raw (Uncalibrated) | 0.1262 | 0.0937 | 0.9139 | 0.8057 |
| Platt Sigmoid Calibration | 0.1130 | 0.0591 | 0.9222 | 0.8093 |
| Isotonic Regression Calibration | 0.1087 | 0.0347 | 0.9202 | 0.8000 |
<!-- /results:calibration -->

Isotonic calibration was selected on development data.

### Extra Metrics (voting models, 28 features, holdout)
<!-- results:extra -->
| Model | MCC | Balanced accuracy | PR-AUC | Log loss | AURC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| XGBoost (calibrated) | 0.6810 | 0.8376 | 0.9078 | 0.3542 | 0.0493 |
| Random Forest | 0.6495 | 0.8254 | 0.8878 | 0.3750 | 0.0604 |
| CatBoost | 0.6767 | 0.8385 | 0.9030 | 0.3615 | 0.0523 |
| LightGBM (tuned) | 0.6767 | 0.8385 | 0.9073 | 0.3563 | 0.0516 |
| TabICLv2 | 0.7061 | 0.8510 | 0.9262 | 0.3085 | 0.0383 |
<!-- /results:extra -->

- **MCC** uses all four outcomes (caught, missed, cleared, falsely flagged). 1 is perfect and 0 is guessing.
- **Balanced accuracy** counts fake and genuine products equally.
- **Log loss** punishes confident wrong scores. Lower is better.
- **AURC** is the average error rate when the model decides only its most certain products first. Lower is better.

### When a Person Should Decide
Scores too close to 50% go to a person. The width of that range is chosen on development data so that the model is at least 90% accurate on the rest. A safety margin (a one-sided 90% Clopper-Pearson bound) is used because a measured 90% on limited data is often luck. The table chooses the range on one half of the development data and checks it on the other half, 300 times, for calibrated XGBoost:

<!-- results:review_rules -->
| Rule | Accuracy when it decides | Runs that reach 90% | Sent to a person | False alarms | Missed fakes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| band | 0.9015 | 0.5800 | 0.1295 | 0.0640 | 0.1163 |
| band + margin | 0.9130 | 0.8433 | 0.1727 | 0.0522 | 0.0999 |
| conformal | 0.9000 | 0.5167 | 0.1466 | 0.0854 | 0.0861 |
| conformal + margin | 0.9120 | 0.8167 | 0.2001 | 0.0708 | 0.0709 |
<!-- /results:review_rules -->

Label-conditional conformal prediction ([Szabadváry et al., 2025](https://arxiv.org/abs/2506.21802)) was also tested. It misses fewer fakes but raises more false alarms and sends more products to a person, so the simpler range with the margin is used. On the holdout, calibrated XGBoost is 91.0% accurate on the 81.5% of products it decides itself. The other four voting models reach 88.5% to 90.6%, so the margin helps but is not a guarantee.

All tables above are generated by `PYTHONPATH=. python scripts/update_results_tables.py`.

---

## 24. Limitations
1. **Raw Interaction Scale**: Generating dynamic bipartite graphs for millions of reviewers in real-time requires distributed graph infrastructure (e.g., Apache Spark GraphX or Neo4j).
2. **Review Text Sentiment**: Reviewer text TF-IDF is summarized at the product level; temporal sentiment shifts within individual product lifecycles are proxied via rating standard deviations.
3. **Cross-Platform Fraud Shift**: Fraud rings adapt across platforms (Amazon, Flipkart, Walmart); topological indicators may require periodic re-weighting.

---

## 25. Future Scope
1. **Heterogeneous Temporal Graph Neural Networks (HTGNN)**: Training continuous-time bipartite GNNs on raw timestamped interaction streams.
2. **LLM Agent-Assisted Review Text Auditing**: Integrating local open-source LLMs (e.g., Gemma 2) to perform syntactic collusion audits on suspicious text clusters.
3. **Browser Extension Deployment**: Packaging the React frontend client into a Chrome WebExtension for real-time fraud warnings while shopping online.

---

## License & Citation
This project is developed for final-year engineering degree requirements.  
Reference study: He, S., Hollenbeck, B., & Proserpio, D. (2022). *Detecting Fake Review Buyers Using Network Structure: Direct Evidence from Amazon.*
