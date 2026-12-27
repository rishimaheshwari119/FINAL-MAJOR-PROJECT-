const ALGORITHMS: Record<string, string> = {
  dummy: 'Dummy baseline',
  logistic_regression: 'Logistic Regression',
  svm_linear: 'SVM (linear)',
  svm_rbf: 'SVM (RBF)',
  random_forest: 'Random Forest',
  xgboost: 'XGBoost',
  lightgbm: 'LightGBM',
  catboost: 'CatBoost',
  stacking: 'Stacking',
  tabicl: 'TabICLv2',
};
const FEATURES: Record<string, string> = {
  review_only: 'review only',
  network_only: 'network only',
  image_only: 'images only',
  text_only: 'text only',
  top2_network: 'top 2 network',
  review_network: 'review + network',
  review_network_image: 'all features',
  all_structured: 'all features',
};

/** "tuned_xgboost" -> "XGBoost, tuned". Unknown names stay as they are. */
export function algorithmLabel(name: string): string {
  const [, prefix = '', key] = name.match(/^(calibrated_|tuned_)?(.*)$/)!;
  return ALGORITHMS[key] ? `${ALGORITHMS[key]}${prefix && `, ${prefix.slice(0, -1)}`}` : name;
}

export const featureLabel = (group: string): string => FEATURES[group] ?? group;

/** "calibrated_review_network_image_xgboost" -> "XGBoost, calibrated (all features)". Unknown names stay as they are. */
export function modelLabel(name: string): string {
  const [, prefix = '', rest] = name.match(/^(calibrated_|tuned_)?(.*)$/)!;
  // Longest first, because "review_network" also starts "review_network_image"
  const group = Object.keys(FEATURES).sort((a, b) => b.length - a.length).find((key) => rest.startsWith(`${key}_`));
  const algorithm = group ? rest.slice(group.length + 1) : rest;
  return ALGORITHMS[algorithm] ? `${algorithmLabel(prefix + algorithm)} (${group ? featureLabel(group) : 'all features'})` : name;
}
