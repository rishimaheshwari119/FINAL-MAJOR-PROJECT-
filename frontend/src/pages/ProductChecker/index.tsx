import React, { useState, useEffect } from 'react';
import { useApp } from '../../context/AppContext';
import { checkProduct, getModelRegistry } from '../../services/api';
import { DecisionBadge } from '../../components/DecisionBadge';
import { EffectBars } from '../../components/EffectBars';
import { ModelVotes } from '../../components/ModelVotes';
import { WhatIf } from '../../components/WhatIf';
import { errorMessage, formatPercent, parseProductId } from '../../utils/format';
import { ModelRegistryItem, PredictionResponse, ProductDetails } from '../../types';
import { Search, AlertTriangle } from 'lucide-react';

export const ProductCheckerPage: React.FC = () => {
  const { selectedModel, setSelectedModel, setLastPrediction } = useApp();
  const [models, setModels] = useState<ModelRegistryItem[]>([]);
  const [productIdInput, setProductIdInput] = useState<string>('1080');
  const [loading, setLoading] = useState<boolean>(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [product, setProduct] = useState<ProductDetails | null>(null);

  useEffect(() => {
    const fetchModels = async () => {
      try {
        const list = await getModelRegistry();
        if (Array.isArray(list) && list.length > 0) {
          setModels(list);
          if (!list.some((m) => m.model_name === selectedModel)) {
            setSelectedModel(list[0].model_name);
          }
        }
      } catch (err) {
        console.warn('Failed to load model registry:', err);
      }
    };
    fetchModels();
  }, []);

  const handleCheckProduct = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();

    const id = parseProductId(productIdInput);
    if (id === null) {
      setError('Please enter a valid numeric Product ID.');
      setPrediction(null);
      return;
    }

    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const result = await checkProduct(id, selectedModel);
      setProduct(result.product);
      setPrediction(result.prediction);
      setLastPrediction(result.prediction);
    } catch (err) {
      setError(errorMessage(err, 'Prediction failed. Check that the backend is running.'));
    } finally {
      setLoading(false);
    }
  };

  // All from the 20% holdout, including two the default model gets wrong (#1452, #1174)
  const sampleProducts = [
    { id: '2168', label: '#2168 (labelled fake)' },
    { id: '1080', label: '#1080 (labelled fake)' },
    { id: '1452', label: '#1452 (labelled fake)' },
    { id: '728', label: '#728 (labelled genuine)' },
    { id: '1174', label: '#1174 (labelled genuine)' },
  ];

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-5">
        <div>
          <h2 className="text-base font-bold text-gray-900">Product Review Risk Checker</h2>
          <p className="text-xs text-gray-500 mt-1">
            Check one product, see why it got its score, and test what would change it.
          </p>
        </div>

        <form onSubmit={handleCheckProduct} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label htmlFor="product-id-input" className="block text-xs font-semibold text-gray-700 uppercase tracking-wider mb-1.5">
                Product ID
              </label>
              <div className="relative">
                <input
                  id="product-id-input"
                  type="text"
                  value={productIdInput}
                  onChange={(e) => {
                    setProductIdInput(e.target.value);
                    if (prediction) setPrediction(null);
                    if (error) setError(null);
                  }}
                  placeholder="e.g. 1080, 205, 501"
                  className="w-full px-3.5 py-2.5 bg-gray-50 border border-gray-300 rounded-md text-sm text-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:bg-white font-mono"
                />
              </div>
            </div>

            <div>
              <label htmlFor="model-select" className="block text-xs font-semibold text-gray-700 uppercase tracking-wider mb-1.5">
                Evaluation Model
              </label>
              <select
                id="model-select"
                value={selectedModel}
                onChange={(e) => {
                  setSelectedModel(e.target.value);
                  if (prediction) setPrediction(null);
                }}
                className="w-full px-3.5 py-2.5 bg-gray-50 border border-gray-300 rounded-md text-sm text-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:bg-white"
              >
                {models.map((m) => (
                  <option key={m.model_name} value={m.model_name}>
                    {m.model_name} ({m.feature_group})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-xs text-gray-500">Quick Samples:</span>
            {sampleProducts.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setProductIdInput(p.id);
                  if (prediction) setPrediction(null);
                  if (error) setError(null);
                }}
                className="text-xs px-2.5 py-1 rounded bg-gray-100 hover:bg-gray-200 text-gray-700 transition-colors font-mono"
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="pt-2">
            <button
              type="submit"
              disabled={loading}
              className="w-full sm:w-auto px-6 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white font-medium text-sm rounded-md transition-colors flex items-center justify-center gap-2"
            >
              <Search size={16} />
              <span>{loading ? 'Analyzing Product...' : 'Check Product'}</span>
            </button>
          </div>
        </form>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-lg text-xs flex items-start gap-2">
          <AlertTriangle size={16} className="shrink-0 mt-0.5 text-red-600" />
          <span>{error}</span>
        </div>
      )}

      {prediction && product && (
        <>
        <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-6">
          <div className="border-b border-gray-100 pb-3 flex items-center justify-between">
            <div>
              <span className="text-xs font-mono text-gray-500 uppercase tracking-wider">Analysis Result</span>
              <h3 className="text-lg font-bold text-gray-900 mt-0.5">
                Product ID #{prediction.product_ID || productIdInput}
              </h3>
            </div>
            <span className="text-xs text-gray-500 font-mono">
              Model: {prediction.model_name}
            </span>
          </div>

          {product.in_training_data && (
            <p className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900">
              The models were trained on this product, so this score looks more accurate than it would on a new product.
            </p>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-gray-50 border border-gray-200 rounded-lg p-4">
              <span className="text-xs text-gray-500 uppercase font-semibold">Decision</span>
              <div className="mt-2">
                <DecisionBadge decision={prediction.decision} />
              </div>
            </div>

            <div className="bg-gray-50 border border-gray-200 rounded-lg p-4">
              <span className="text-xs text-gray-500 uppercase font-semibold">Fake Probability</span>
              <div className="mt-2">
                <span className="text-2xl font-bold font-mono text-gray-900">
                  {(prediction.p_fake * 100).toFixed(1)}%
                </span>
                <span className="text-xs text-gray-500 block mt-0.5">
                  {prediction.probability_type} likelihood
                </span>
              </div>
            </div>

            <div className="bg-gray-50 border border-gray-200 rounded-lg p-4">
              <span className="text-xs text-gray-500 uppercase font-semibold">Risk Score</span>
              <div className="mt-2">
                <span className="text-2xl font-bold font-mono text-blue-600">
                  {prediction.risk_score} <span className="text-xs font-normal text-gray-500">/ 100</span>
                </span>
                <span className="text-xs text-gray-500 block mt-0.5">Continuous risk index</span>
              </div>
            </div>

            <div className="bg-gray-50 border border-gray-200 rounded-lg p-4">
              <span className="text-xs text-gray-500 uppercase font-semibold">Risk Category</span>
              <div className="mt-2">
                <span
                  className={`inline-block px-2.5 py-1 rounded text-xs font-bold font-mono uppercase ${
                    prediction.risk_tier === 'HIGH_RISK'
                      ? 'bg-red-100 text-red-800 border border-red-200'
                      : prediction.risk_tier === 'MODERATE_RISK'
                      ? 'bg-amber-100 text-amber-800 border border-amber-200'
                      : 'bg-emerald-100 text-emerald-800 border border-emerald-200'
                  }`}
                >
                  {prediction.risk_tier.replace('_', ' ')}
                </span>
                <span className="text-xs text-gray-500 block mt-0.5">
                  Rating: {prediction.trust_adjusted_rating.toFixed(2)} ★ (adjusted)
                </span>
              </div>
            </div>
          </div>

          {prediction.decision === 'REVIEW' && prediction.review_band && (
            <p className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900">
              The model is not sure. It hands scores between {formatPercent(prediction.review_band[0], 0)} and{' '}
              {formatPercent(prediction.review_band[1], 0)} to a person instead of guessing.
            </p>
          )}

          <EffectBars prediction={prediction} />
        </div>

        <WhatIf key={`what-if-${product.product_ID}-${prediction.model_name}`} product={product} modelName={prediction.model_name} />
        <ModelVotes key={`votes-${product.product_ID}`} productId={product.product_ID} />
        </>
      )}
    </div>
  );
};
