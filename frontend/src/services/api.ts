/** Client for the FastAPI backend (VITE_API_BASE_URL, default http://localhost:8000). */
import {
  BulkResponse,
  ClusteringDetailsResponse,
  DashboardOverview,
  ErrorSummary,
  FeatureRanges,
  GlobalShapResponse,
  HealthResponse,
  ModelMetricRecord,
  ModelRegistryItem,
  ModelVotesResponse,
  NetworkGraphResponse,
  PredictionPayload,
  PredictionResponse,
  ProductDetails,
  ReviewerGroupsResponse,
} from '../types';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

async function fetchJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${endpoint}`, {
    ...options,
    headers: { 'Content-Type': 'application/json' },
  });
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({ detail: null }));
    const fallback = `HTTP ${response.status} ${response.statusText}`;
    throw new Error(typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : fallback);
  }
  return response.json();
}

export const checkApiHealth = () => fetchJson<HealthResponse>('/health');
export const getDashboardOverview = () => fetchJson<DashboardOverview>('/dashboard/overview');
export const getModelRegistry = () => fetchJson<ModelRegistryItem[]>('/models/registry');
export const getModelMetrics = () => fetchJson<ModelMetricRecord[]>('/models/metrics');
export const getGlobalShap = () => fetchJson<GlobalShapResponse>('/explainability/global');
export const getClusteringDetails = () => fetchJson<ClusteringDetailsResponse>('/clustering/details');
export const getProductDetails = (id: number) => fetchJson<ProductDetails>(`/products/${id}`);
export const getNetworkGraph = (noiseLevel = 0.1) =>
  fetchJson<NetworkGraphResponse>(`/network/graph?noise_level=${noiseLevel}`);
export const predictProduct = (payload: PredictionPayload) =>
  fetchJson<PredictionResponse>('/predict/product', { method: 'POST', body: JSON.stringify(payload) });
export const getFeatureRanges = () => fetchJson<FeatureRanges>('/features/ranges');
export const getModelVotes = (id: number) => fetchJson<ModelVotesResponse>(`/products/${id}/votes`);
export const getBulkSample = () => fetchJson<{ csv: string }>('/bulk/sample');
export const predictBulk = (csv: string) =>
  fetchJson<BulkResponse>('/predict/bulk', { method: 'POST', body: JSON.stringify({ csv }) });
export const getReviewerGroups = () => fetchJson<ReviewerGroupsResponse>('/groups');
export const getErrorSummary = () => fetchJson<ErrorSummary>('/errors/summary');

export const DEFAULT_MODEL = 'calibrated_review_network_image_xgboost';

/** Look a product up and score it with its own features. */
export async function checkProduct(id: number, modelName = DEFAULT_MODEL) {
  const product = await getProductDetails(id);
  const prediction = await predictProduct({
    product_ID: id,
    displayed_rating: product.displayed_rating,
    model_name: modelName,
    features: product.features,
  });
  return { product, prediction };
}
