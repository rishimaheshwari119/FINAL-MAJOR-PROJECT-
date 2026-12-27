/** Types of the API responses; keep in step with src/api/main.py. */

export type RiskTier = 'LOW_RISK' | 'MODERATE_RISK' | 'HIGH_RISK';

export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
}

export interface DatasetStatistics {
  total_products: number;
  fake_products_count: number;
  genuine_products_count: number;
  fake_prevalence_pct: number;
  features_count: number;
}

export interface ModelStatistics {
  registered_models_count: number;
  best_validated_model: string | null;
  best_fake_f1: number | null;
  best_roc_auc: number | null;
}

export interface FeatureGroupInfo {
  name: string;
  feature_count: number;
  key: string;
}

export interface FeatureProgressionItem {
  group: string;
  f1: number;
  auc: number;
  features: number;
  protocol?: string;
}

export interface TopModelItem {
  model: string;
  f1: number;
  auc: number;
  type: string;
  accuracy?: number | null;
}

export interface DashboardOverview {
  status: string;
  dataset_statistics: DatasetStatistics;
  model_statistics: ModelStatistics;
  feature_groups: FeatureGroupInfo[];
  feature_group_progression?: FeatureProgressionItem[];
  top_models?: TopModelItem[];
  protocol_summary?: Record<string, number>;
  clustering_summary?: {
    optimal_k: number;
    optimal_silhouette: number;
  };
  shap_summary?: {
    network_pct: number | null;
  };
  recent_experiments: ExperimentRecord[];
  system_status: {
    api_version: string;
    environment: string;
    models_loaded: number;
    timestamp: string;
  };
}

export interface ModelRegistryItem {
  model_name: string;
  filename: string;
  feature_group: string;
  required_features_count: number;
  required_features: string[];
  description: string;
}

export type Decision = 'FAKE' | 'GENUINE' | 'REVIEW';

export interface FeatureEffect {
  feature: string;
  label: string;
  group: 'review' | 'network' | 'image';
  value: number;
  typical_value: number;
  effect: number;
}

export type FeatureRanges = Record<string, { label: string; low: number; typical: number; high: number }>;

export interface VoteSplit {
  fake_votes: number;
  products: number;
  really_fake: number;
}

export interface ModelVotesResponse {
  product_ID: number;
  votes: { model_name: string; label: string; p_fake: number; votes_fake: boolean }[];
  fake_votes: number;
  same_split_on_holdout: VoteSplit | null;
}

export interface BulkResult {
  rank: number;
  product_ID: string;
  p_fake: number;
  risk_tier: RiskTier;
  decision: Decision;
  main_reason: string | null;
}

export interface BulkResponse {
  model_name: string;
  results: BulkResult[];
  skipped: { row: number; columns: string[] }[];
}

export interface MistakeGroup {
  count: number;
  sent_to_review: number;
  differences: { label: string; wrong: number; right: number }[];
  examples: {
    product_ID: number;
    p_fake: number;
    reasons: { label: string; value: number; typical_value: number; effect: number }[];
  }[];
}

export interface ReviewerGroup {
  group_id: number;
  score: number;
  flagged: boolean;
  members: number;
  targets: number;
  brands: number;
  first_review: string;
  last_review: string;
  median_spread_days: number;
  signals: Record<string, number>;
  five_star: number;
  one_star: number;
  verified: number;
  copied_text: number;
  reviews: { reviewer: number; product: number; rating: number; date: string }[];
}

export interface ReviewerGroupsResponse {
  source: string;
  reviews: number;
  reviewers: number;
  products: number;
  flag_score: number;
  flag_copied: number;
  signals: Record<string, string>;
  groups: ReviewerGroup[];
  shuffled: { runs: number; groups: number; flagged: number; highest_score: number };
  hidden_test: { disguise: number; hidden_groups: number; found: number; flagged: number }[];
  behaviour: {
    reviews_from: string;
    reviews: number;
    five_star: number;
    one_star: number;
    verified: number;
    median_words: number;
    helpful_votes: number;
  }[];
}

export interface ErrorSummary {
  model_name: string;
  holdout_products: number;
  correct: number;
  missed_fakes: MistakeGroup;
  false_alarms: MistakeGroup;
  human_review: {
    half_width: number;
    holdout_review_share: number;
    holdout_accuracy_all: number;
    holdout_accuracy_decided: number;
    holdout_accuracy_reviewed: number;
  } | null;
  votes: VoteSplit[];
}

export interface PredictionPayload {
  product_ID?: number;
  displayed_rating: number;
  model_name: string;
  features: Record<string, number>;
}

export interface PredictionResponse {
  product_ID?: number;
  model_name: string;
  model_version: string;
  p_fake: number;
  probability_type: 'calibrated' | 'raw';
  calibration_method: string;
  is_fake_prediction: boolean;
  decision: Decision;
  review_band: [number, number] | null;
  p_typical: number;
  effects: FeatureEffect[];
  risk_score: number;
  risk_tier: RiskTier;
  trust_adjusted_rating: number;
  explanation_english: string;
  explanation_hindi: string;
  explanation_hinglish: string;
}

export interface ProductDetails {
  product_ID: number;
  displayed_rating: number;
  risk_score: number;
  risk_tier: RiskTier;
  trust_adjusted_rating: number;
  in_training_data: boolean;
  features: Record<string, number>;
}

export interface ExperimentRecord {
  experiment_id: string;
  source_script?: string;
  algorithm: string;
  feature_group: string;
  dataset_fingerprint?: string;
  split_protocol?: string;
  evaluation_type: string;
  random_seed?: number;
  parameters?: string;
  results_path?: string;
  artifact_path?: string;
  accuracy?: number;
  roc_auc?: number;
  fake_f1?: number;
  pr_auc?: number;
  brier_score?: number;
  execution_status?: string;
  verification_status?: string;
}

export interface ModelMetricRecord {
  experiment_id: string;
  model: string;
  feature_group: string;
  accuracy: number;
  fake_precision: number;
  fake_recall: number;
  fake_f1: number;
  cv_fake_f1?: number | null;
  macro_f1?: number;
  weighted_f1?: number;
  roc_auc: number;
  pr_auc: number;
  mcc?: number;
  brier_score?: number;
  specificity?: number;
  sensitivity?: number;
  evaluation_protocol?: string;
  evaluation_type?: string;
  false_positive_rate?: number;
  tp?: number;
  tn?: number;
  fp?: number;
  fn?: number;
  confusion_matrix?: string;
  expected_calibration_error?: number;
}

export interface ShapFeatureItem {
  feature: string;
  mean_abs_shap: number;
  percent_importance: number;
  modality: 'network' | 'review' | 'image' | 'other';
}

export interface GlobalShapResponse {
  features: ShapFeatureItem[];
  modality_breakdown: Record<string, number>;
  total_features: number;
  top_feature: string;
}

export interface ClusteringSweepMetric {
  k: number;
  inertia: number;
  silhouette: number;
  davies_bouldin: number;
  calinski_harabasz: number;
}

export interface ClusterProfile {
  cluster_ID: number;
  n_products: number;
  share_of_total: number;
  ground_truth_fake_prevalence: number;
  ground_truth_fake_count: number;
  mean_p_fake_predicted: number;
  pct_predicted_fake_threshold_05: number;
  pct_predicted_fake_threshold_07: number;
  mean_avg_review_rating?: number;
  mean_n_of_reviews?: number;
  mean_clustering_coef?: number;
  mean_w_degree?: number;
  ground_truth_genuine_prevalence?: number;
}

export interface ClusteringDetailsResponse {
  sweep_metrics: ClusteringSweepMetric[];
  k2_profiles: ClusterProfile[];
  k20_profiles: ClusterProfile[];
  optimal_k: number | null;
  optimal_silhouette: number | null;
  clustering_summary?: ClusteringSummaryResponse;
}

export interface ClusteringSummaryResponse {
  available_k_values: number[];
  selected_k: number | null;
  selection_criterion: string;
  silhouette_score: number | null;
  davies_bouldin_score: number | null;
  calinski_harabasz_score: number | null;
  cluster_count: number | null;
  dataset_identifier: string;
  result_source: string;
  optimal_k?: number | null;
  optimal_silhouette?: number | null;
  cluster_profiles?: ClusterProfile[];
}

export interface GraphNode {
  id: string;
  label: string;
  type: 'reviewer' | 'product';
  is_suspicious: boolean;
  degree: number;
  position: { x: number; y: number };
  pagerank?: number;
  clustering_coef?: number | null;
  weighted_degree?: number | null;
  eigenvector_cent?: number | null;
  coordinated_edge_ratio?: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  is_fake: boolean;
  weight: number;
}

export interface NetworkGraphResponse {
  nodes: GraphNode[];
  edges: GraphEdge[];
  stats: {
    total_nodes: number;
    total_edges: number;
    reviewer_nodes: number;
    product_nodes: number;
    ring_reviewers: number;
    target_products: number;
  };
  mode: string;
}
