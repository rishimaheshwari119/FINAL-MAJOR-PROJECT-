# List of changes, for updating the report

Everything changed since the version of 3 November 2026. "Holdout" means the 666 products (20%) kept aside for the final test.

## 1. Numbers to replace in the report

| What | Old | New |
| :--- | :--- | :--- |
| Best model | LightGBM, picked using the test set (F1 0.8193) | **TabICLv2**, picked by cross-validation |
| Best holdout ROC-AUC / fake F1 / accuracy | - | **0.9395 / 0.8270 / 0.8574** |
| Best older model (CatBoost), holdout ROC-AUC / F1 | - | 0.9208 / 0.8128 |
| Cross-validation F1, TabICLv2 / CatBoost | - / 0.832 | 0.854 / 0.829 |
| GraphSAGE ROC-AUC / F1 | 0.510 / 0.446 | **0.898 / 0.782** |
| Node2Vec ROC-AUC / F1 | 0.900 / 0.786 | 0.898 / 0.788 |
| Spectral embeddings ROC-AUC / F1 | 0.894 / 0.792 | 0.905 / 0.800 |
| KNN averaging ROC-AUC / F1 | 0.913 / 0.789 | 0.915 / 0.800 |
| Calibration error, before / after isotonic | 0.390 / 0.258 | **0.094 / 0.035** |
| Fake products in the dataset | 25.61% | **42.08%** |
| Real fake share of the high-risk cluster (k = 2) | 90.82% | **79.24%** |
| Top feature importance (clustering coefficient) | 1607% on the dashboard | **16.07%** |
| Backend / frontend tests | 37 / 22 | **81 / 24** |
| Dashboard pages | 6 | **10** |

The gain of TabICLv2 over CatBoost in ROC-AUC (0.019 on the holdout, 95% interval 0.010 to 0.029) is statistically clear. Its F1 gain (0.014) is within chance, so do not call that one proven.

## 2. Mistakes that were fixed

- **GraphSAGE:** predictions were matched to the wrong products, which made it look like guessing. It also saved its weights one step too late.
- **Choosing the best model:** it was picked on the test set. It is now picked by cross-validation on the other 80%.
- **Calibration:** the old numbers came from the wrong data.
- **Dashboard:** some values were invented or scaled wrongly. All now come from result files or live calculations.
- **Product Checker:** it warns when the model was trained on the product being checked.
- **Documentation:** wrong scores in the model list and dataset guide were replaced. Tables are now generated from the result files.
- **"Zero leakage":** this claim was removed. Write instead: *"No test labels were used in training. The network features came precomputed with the dataset."*
- **Docker:** it now uses Python 3.14, which the packages need. The image itself has not been built yet.

## 3. New algorithm

**TabICLv2** (2026) is a transformer pretrained on synthetic tables. It reads the labelled products as examples and needs no training or tuning on our data. It beat CatBoost on ROC-AUC in all 10 cross-validation folds.

**Leiden with the Constant Potts Model** replaces Louvain for splitting reviewers into groups. On hidden made-up groups it finds the same share as Louvain, so do not write that it is more accurate. It guarantees connected groups and gives smaller ones: the largest has 11 people, not 94.

**Safety margin for the human-review range.** On 300 repeated splits, the range reaches 90% accuracy in 84% of runs for calibrated XGBoost, against 58% without the margin.

**New metrics:** MCC, balanced accuracy, PR-AUC, log loss and AURC (see the README).

Tried or considered, and left out:

- **Conformal prediction with a reject option (2025):** misses fewer fakes, but raises more false alarms and sends more products to a person at the same accuracy.
- **Averaging TabICLv2 with CatBoost or XGBoost:** no better than TabICLv2 alone in cross-validation.
- **Review text score added to the models:** no gain beyond chance.
- **TabPFN-3:** not tested, because its licence does not allow hosting it. Do not write that TabICLv2 beats it.

## 4. New features

| Feature | Page | What it does |
| :--- | :--- | :--- |
| Why this score? | Product Checker | Bars show how much each feature raised or lowered the score (Shapley values). Works for every model, in English, Hindi and Hinglish |
| What if? | Product Checker | Sliders change eight features and the score updates live |
| Model vote | Product Checker | Five algorithms judge the same product |
| Needs human review | Product Checker, Bulk Check | Scores from 32% to 68% go to a person |
| Reviewer Groups | New page | Finds groups of people who gave extreme ratings to the same products |
| Compare Products | New page | Explains the gap between two products' scores |
| Bulk Check | New page | Ranks up to 5,000 products from a CSV file |
| Model Mistakes | New page | Every type of holdout mistake, with examples |

Results of these features (calibrated XGBoost, holdout):

- Sending 18.5% of products to a person raises accuracy on the rest from 84.5% to 91.0%.
- When all five models say fake, 209 of 241 products (87%) are fake. When none does, 38 of 349 (11%) still are.
- 59 fakes were missed and 44 genuine products were wrongly flagged. Missed fakes share 16 reviewers with other products (median); caught ones share 208.

## 5. Code changes

- About a third shorter after repeated code was merged, before the new features were added (12,138 to 8,198 lines).
- Removed: an unreachable page, an unused demo mode, three unused components and `legacy/`, which held copies of files in `code/`.
- Comments, messages and page texts were rewritten in plain language. This did not change any results.
- The files in `code/` are by the authors of the original paper and are unchanged.

## 6. New API addresses

`POST /predict/bulk`, `GET /bulk/sample`, `GET /products/{id}/votes`, `GET /features/ranges`, `GET /errors/summary`. `POST /predict/product` now also returns `decision`, `review_band`, `p_typical` and `effects`.

## 7. Report sections to update

- **Abstract and conclusion:** best model and its scores.
- **Literature review:** 32 papers with links in [RESEARCH_PAPERS.md](RESEARCH_PAPERS.md).
- **Method:** TabICLv2, Shapley explanations, human-review rule, choosing models by cross-validation.
- **Results:** every number in section 1, and the results in section 4.
- **Screenshots:** retake them. The saved ones do not show the new pages.
- **Limitations:** the graph models use a similarity graph, not real reviewer links. The human-review rule reached its 90% target for two of the five models. Explanations describe the model, not the cause of fraud.
