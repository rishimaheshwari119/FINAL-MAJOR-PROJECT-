# Research papers used in this project

32 papers, each with a link, how much of it was read, what it found, and where the project uses it.
This is a selection, not every paper on fake reviews: one recent survey (paper 4) alone covers 211 studies.

**How much was read**

- **Full**: the whole paper.
- **Key sections**: the parts that matter here (usually abstract, method, results and limits).
- **Abstract**: abstract, sometimes with the introduction. Read the full paper before citing details from it.

## Which paper is behind which feature

| Feature | Where in the app | Papers |
| :--- | :--- | :--- |
| Dataset and the 28 features | Everywhere | 1, 2 |
| Extremist reviewer groups | Reviewer Groups | 25 to 30 |
| "Why this score?" bars, with totals per feature type | Product Checker | 16, 19 |
| What-if sliders | Product Checker | 21 |
| "Needs human review" | Product Checker, Bulk Check | 1, 17, 18, 22, 31, 32 |
| Model vote | Product Checker | 17 |
| Compare two products | Compare Products | 19 |
| Bulk check | Bulk Check | 1, 3 |
| Where the model fails | Model Mistakes | 3, 4, 8 |
| Global feature importance | Clustering & Explainability | 20 |
| Tree models and TabICLv2 | Model Comparison | 23, 24 |
| Graph models | Network Analysis | 5, 7, 8, 9 |

## Fake reviews

**1. He, Hollenbeck, Overgoor, Proserpio, Tosyali (2022). Detecting fake-review buyers using network structure: Direct evidence from Amazon. PNAS.**
[Journal](https://doi.org/10.1073/pnas.2211932119) · [Open version](https://arxiv.org/abs/2410.17507) · Read: full
- The base paper for this project. Products were labelled by watching sellers recruit reviewers in Facebook groups.
- Random Forest AUC: network features 0.890, metadata 0.874, text 0.857, images 0.592, all together 0.932. Clustering coefficient and eigenvector centrality matter most.
- It warns that punishing sellers wrongly is costly, which supports sending unsure cases to a person.
- Our best holdout AUC is 0.9395 (TabICLv2). The data split differs from theirs, so this is not proof of beating the paper. Their F1 of 0.860 equals their accuracy, so it looks like an average over both classes; do not compare it with our F1 for the fake class.

**2. He, Hollenbeck, Proserpio (2022). The Market for Fake Reviews. Marketing Science 41(5).**
[Journal](https://doi.org/10.1287/mksc.2022.1353) · [Open version](https://mpra.ub.uni-muenchen.de/105507/) · Read: key sections of the open version
- Follows about 1,500 products that bought reviews. Ratings rise briefly, then the share of one-star reviews grows. Amazon deleted many of the reviews, but on average only after more than 100 days.
- Used for: why review timing and star shares are features, and why early detection is useful.

**3. Oak, Shafiq (2024). Understanding Underground Incentivized Review Services. CHI.**
[Journal](https://doi.org/10.1145/3613904.3642342) · [Open version](https://arxiv.org/abs/2102.04217) · Read: key sections
- Studies the people who run review-buying services. They change their behaviour to avoid detection, so technology alone is not enough.
- Used for: showing mistakes openly and keeping a person in the loop.

**4. Yang et al. (2027). A survey on fake review detection: From pre-trained language models to large language models. Information Fusion 138, 104715.**
[Journal](https://doi.org/10.1016/j.inffus.2026.104715) · Read: abstract and introduction (paid)
- Covers 211 studies. Asks for models that show uncertainty and can be explained, and warns that different labels and splits make results hard to compare.
- Used for: the main argument for the explanation, human-review and mistakes features.

**5. Duma et al. (2025). An analysis of graph neural networks for fake review detection: A systematic literature review. Neurocomputing 623, 129341.**
[Journal](https://doi.org/10.1016/j.neucom.2025.129341) · Read: abstract and introduction (paid)
- Used for: background on the graph models.

**6. Naveen, Handa (2026). AI-Generated Fake Review Detection in E-Commerce: A Unified Taxonomy and Multi-Stakeholder Roadmap. Computers in Human Behavior: Artificial Humans.**
[Journal, open access](https://doi.org/10.1016/j.chbah.2026.100359) · Read: key sections
- Sorts the methods for finding AI-written reviews. Used for: background and future work.

**7. Yu et al. (2022). Graph Learning for Fake Review Detection. Frontiers in Artificial Intelligence.**
[Journal, open access](https://doi.org/10.3389/frai.2022.922589) · Read: key sections
- Lists explanation and imperfect data as open problems for graph methods.

**8. Dou et al. (2020). Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters (CARE-GNN). CIKM.**
[Open version](https://arxiv.org/abs/2008.08692) · Read: key sections
- Fraudsters hide by linking to normal users. This fits our missed fakes, which have few shared reviewers and look like ordinary products.

**9. Liu et al. (2021). Pick and Choose: A GNN-based Imbalanced Learning Approach for Fraud Detection (PC-GNN). WWW.**
[Journal](https://doi.org/10.1145/3442381.3449989) · Read: abstract
- Used for: background on uneven classes in fraud graphs.

**10. Rayana, Akoglu (2015). Collective Opinion Spam Detection (SpEagle). KDD.**
[Journal](https://doi.org/10.1145/2783258.2783370) · Read: abstract
- Combines the review network with review details, the same idea as our joined feature sets.

**11. Mukherjee, Liu, Glance (2012). Spotting Fake Reviewer Groups in Consumer Reviews. WWW.**
[Journal](https://doi.org/10.1145/2187836.2187863) · Read: key sections
- Group behaviour reveals more than single reviews or their wording. Supports the shared-reviewer features.

**12. Jindal, Liu (2008). Opinion Spam and Analysis. WSDM.**
[Journal](https://doi.org/10.1145/1341531.1341560) · Read: abstract
- One of the first studies of fake reviews. Used for: history.

**13. Ott, Choi, Cardie, Hancock (2011). Finding Deceptive Opinion Spam by Any Stretch of the Imagination. ACL.**
[Open access](https://aclanthology.org/P11-1032/) · Read: key sections
- A text model reached about 90% accuracy where human judges reached only 53 to 62%.

**14. Salminen et al. (2022). Creating and detecting fake reviews of online products. Journal of Retailing and Consumer Services.**
[Journal, open access](https://doi.org/10.1016/j.jretconser.2021.102771) · Read: key sections
- F1 of 0.97 on its own generated reviews, but only 64% accuracy on a separate dataset. A warning against trusting text-only scores.

**15. Meng et al. (2025). Large Language Models as 'Hidden Persuaders': Fake Product Reviews are Indistinguishable to Humans and Machines. arXiv.**
[Open version](https://arxiv.org/abs/2506.13313) · Read: key sections
- People tell real from AI-written reviews with 50.8% accuracy, close to guessing.
- Papers 13 to 15 are why this project relies on network and behaviour, not on reading the text. They also mean a human reviewer needs evidence such as the "Why this score?" bars, not just the review text.

**16. Shajalal et al. Do the Explanations Make Sense? CEUR Workshop Proceedings 4017.**
[Open access](https://ceur-ws.org/Vol-4017/paper_31.pdf) · Read: key sections
- In a study with 12 people, highlighting single words helped little; they wanted the whole picture.
- Used for: showing a typical value beside each feature and totals per feature type.

**25. Gupta, Aggarwal, Chakraborty (2020). Detecting and characterizing extremist reviewer groups in online product reviews. arXiv.**
[arXiv](https://arxiv.org/abs/2004.05865) · Read: abstract
- Labelled 923 candidate groups of Amazon reviewers by hand and classified them with 8 features. A 3-layer perceptron worked best.
- **Used for**: the idea of the Reviewer Groups page. We link people by shared products instead of brands, and we have no labelled groups.

**26. Jiang, Zhang, Li, Chiu, Fang, Ji (2025). Spammer group detection based on cascading and clustering of core figures. Cybersecurity 8, 47.**
[Journal](https://doi.org/10.1186/s42400-024-00313-w) · Read: abstract
- Links reviewers by how they behave together, splits the network with Louvain and then judges each group. This is the closest recent work to our method.

**27. Li, Fan, Ji, Wang, Zhuo, Zhou, Liang (2026). Temporal Knowledge Consistency for Spammer Groups Detection via Contrastive Learning. IEEE Trans. Computational Social Systems 13(1), 956-970.**
[Journal](https://doi.org/10.1109/TCSS.2025.3592663) · Read: abstract
- Learns how groups behave over time without labels. It supports using review dates as a signal.

**28. Li et al. (2025). Temporal neighbor sequence-based interpretable spammer groups detection on e-commerce platform. Information Processing & Management 62(6), 104177.**
Read: title and record only
- Used for: background. It shows that group detection that can be explained is a current topic.

**29. Traag, Waltman, van Eck (2019). From Louvain to Leiden: guaranteeing well-connected communities. Scientific Reports 9, 5233.**
[Open version](https://arxiv.org/abs/1810.08473) · Read: abstract
- Louvain can return communities that are not connected inside. Leiden cannot. We use it to split the reviewer network.

**30. Felipe, Avrachenkov, Menasché (2025). From Leiden to Pleasure Island: The Constant Potts Model for community detection as a hedonic game. Physica A 680, 130989.**
[Open version](https://arxiv.org/abs/2509.03834) · Read: abstract
- Studies the Constant Potts Model, the quality function we use with Leiden.

## Methods

**17. Hendrickx et al. (2024). Machine Learning with a Reject Option: A Survey.**
[Open version](https://arxiv.org/abs/2107.11277) · Read: key sections
- A model may refuse to answer when it is close to the boundary. This is the "Needs human review" rule.

**18. Geifman, El-Yaniv (2017). Selective Classification for Deep Neural Networks. NeurIPS.**
[Open version](https://arxiv.org/abs/1705.08500) · Read: key sections
- Choose the refusal limit from a target error rate, using a bound instead of the measured error. We picked the narrowest band whose lower bound reaches 90% accuracy on development data. They also correct for trying many limits; we do not.

**19. Lundberg, Lee (2017). A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS.**
[Open version](https://arxiv.org/abs/1705.07874) · Read: key sections
- Shapley values share a prediction fairly between features, and the parts add up. Used in `shapley_effects`.

**20. Lundberg, Erion, Lee (2018). Consistent Individualized Feature Attribution for Tree Ensembles (TreeSHAP).**
[Open version](https://arxiv.org/abs/1802.03888) · Read: key sections
- Fast exact version for tree models. Used for the global importance chart.

**21. Wachter, Mittelstadt, Russell (2018). Counterfactual Explanations without Opening the Black Box: Automated Decisions and the GDPR.**
[Open version](https://arxiv.org/abs/1711.00399) · Read: abstract
- Explain a decision by showing what would have changed it. The idea behind the sliders.

**22. Guo et al. (2017). On Calibration of Modern Neural Networks. ICML.**
[Open version](https://arxiv.org/abs/1706.04599) · Read: key sections
- Raw scores are often overconfident and need calibration before people act on them.

**23. Grinsztajn, Oyallon, Varoquaux (2022). Why do tree-based models still outperform deep learning on tabular data? NeurIPS.**
[Open version](https://arxiv.org/abs/2207.08815) · Read: key sections
- Tree models are strong on medium-sized tables like ours (3,327 products).

**24. Qu, Holzmüller, Varoquaux, Le Morvan (2026). TabICLv2: A better, faster, scalable, and open tabular foundation model.**
[Open version](https://arxiv.org/abs/2602.11139) · Read: key sections
- A pre-trained model for tables. It is the best model in this project, but too slow for live sliders.

**31. Szabadváry, Löfström, Johansson, Sönströd, Ahlberg, Carlsson (2025). Classification with reject option: Distribution-free error guarantees via conformal prediction. Machine Learning with Applications 20, 100664.**
[Open version](https://arxiv.org/abs/2506.21802) · Read: key sections
- The model decides only when conformal prediction leaves exactly one possible label. We tested it against our band and kept the band (see the README).

**32. Johansson, Sönströd (2026). Conformalized classifiers with reject option. Machine Learning with Applications 23, 100838.**
[Journal](https://doi.org/10.1016/j.mlwa.2026.100838) · Read: title and record only
- Used for: background. The reject option is still being developed.

## Our results for the new features

All on the 666 holdout products, with calibrated XGBoost unless noted.

- **Human review:** sending 18.5% of products to a person raises accuracy on the rest from 84.5% to 91.0%, above the 90% target set on development data. On the products handed over, the model is right only 56.1% of the time.
- **Model vote:** when all five models say fake, 209 of 241 products (87%) really are. When none does, 38 of 349 (11%) are still fake.
- **Mistakes:** 59 missed fakes and 44 false alarms. Missed fakes share a median of 16 reviewers with other products; caught fakes share 208.
- **Explanations:** the effects add up exactly to the score difference from a typical product. They describe the model, not the cause of fraud.
