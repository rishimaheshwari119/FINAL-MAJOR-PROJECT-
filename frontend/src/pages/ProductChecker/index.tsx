import React, { useState, useEffect } from 'react';
import { useApp } from '../../context/AppContext';
import { checkProduct, getModelRegistry } from '../../services/api';
import { DecisionBadge } from '../../components/DecisionBadge';
import { EffectBars } from '../../components/EffectBars';
import { ModelVotes } from '../../components/ModelVotes';
import { ScoreMeter } from '../../components/ScoreMeter';
import { WhatIf } from '../../components/WhatIf';
import { errorMessage, formatPercent, parseProductId } from '../../utils/format';
import { modelLabel } from '../../utils/modelNames';
import { ModelRegistryItem, PredictionResponse, ProductDetails } from '../../types';
import { Search, AlertTriangle } from 'lucide-react';

const RISK_LEVELS: Record<string, string> = { LOW_RISK: 'Low', MODERATE_RISK: 'Moderate', HIGH_RISK: 'High' };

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
    <div className="space-y-6 max-w-6xl mx-auto">
      <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-5">
        <div>
          <h2 className="text-lg font-bold text-gray-900">Product Review Risk Checker</h2>
          <p className="text-sm text-gray-600 mt-1">
            Check one product, see why it got its score, and test what would change it.
          </p>
        </div>

        <form onSubmit={handleCheckProduct} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label htmlFor="product-id-input" className="block text-sm font-medium text-gray-700 mb-1.5">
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
              <label htmlFor="model-select" className="block text-sm font-medium text-gray-700 mb-1.5">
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
                    {modelLabel(m.model_name)}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-sm text-gray-500">Try:</span>
            {sampleProducts.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setProductIdInput(p.id);
                  if (prediction) setPrediction(null);
                  if (error) setError(null);
                }}
                className="text-sm px-3 py-1 rounded-full bg-gray-100 hover:bg-blue-50 hover:text-blue-700 text-gray-700 transition-colors tabular-nums"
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
        <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-lg text-sm flex items-start gap-2">
          <AlertTriangle size={16} className="shrink-0 mt-0.5 text-red-600" />
          <span>{error}</span>
        </div>
      )}

      {prediction && product && (
        <>
        <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-6">
          <div className="border-b border-gray-100 pb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-lg font-bold text-gray-900">Product #{product.product_ID}</h3>
              <p className="text-sm text-gray-500 mt-0.5">Scored by {modelLabel(prediction.model_name)}</p>
            </div>
            <DecisionBadge decision={prediction.decision} />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] gap-8 items-center">
            <ScoreMeter score={prediction.p_fake} decision={prediction.decision} />
            <dl className="divide-y divide-gray-100 text-sm">
              {[
                ['Risk level', RISK_LEVELS[prediction.risk_tier] ?? prediction.risk_tier],
                ['Rating shown to buyers', `${product.displayed_rating.toFixed(2)} ★`],
                ['Rating adjusted for risk', `${prediction.trust_adjusted_rating.toFixed(2)} ★`],
              ].map(([name, value]) => (
                <div key={name} className="flex justify-between gap-4 py-2.5">
                  <dt className="text-gray-600">{name}</dt>
                  <dd className="font-semibold text-gray-900 tabular-nums">{value}</dd>
                </div>
              ))}
            </dl>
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
