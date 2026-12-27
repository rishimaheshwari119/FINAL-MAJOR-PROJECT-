import React, { useEffect, useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { DEFAULT_MODEL, getFeatureRanges, predictProduct } from '../services/api';
import { ProductDetails } from '../types';
import { errorMessage, formatPercent, formatPoints, formatValue } from '../utils/format';
import { DecisionBadge } from './DecisionBadge';

const SLIDERS = [
  'eigenvector_cent', 'clustering_coef', 'w_degree', 'n_of_reviews',
  'avg_review_rating', 'share_5star', 'avg_days_between_reviews', 'share_photo',
];

/** Change a product's features and watch the model's score react. */
export const WhatIf: React.FC<{ product: ProductDetails; modelName: string }> = ({ product, modelName }) => {
  // TabICLv2 needs about 5 seconds per score, too slow for a slider.
  const model = modelName.includes('tabicl') ? DEFAULT_MODEL : modelName;
  const [changes, setChanges] = useState<Record<string, number>>({});
  const [settled, setSettled] = useState(changes);

  useEffect(() => {
    const timer = setTimeout(() => setSettled(changes), 150);
    return () => clearTimeout(timer);
  }, [changes]);

  const score = (features: Record<string, number>) =>
    predictProduct({ displayed_rating: product.displayed_rating, model_name: model, features });
  const ranges = useQuery({ queryKey: ['feature-ranges'], queryFn: getFeatureRanges });
  const original = useQuery({
    queryKey: ['what-if', product.product_ID, model, {}],
    queryFn: () => score(product.features),
  });
  const changed = useQuery({
    queryKey: ['what-if', product.product_ID, model, settled],
    queryFn: () => score({ ...product.features, ...settled }),
    placeholderData: keepPreviousData,
  });

  const error = ranges.error || original.error || changed.error;
  if (error) return <p role="alert" className="text-xs text-red-700">{errorMessage(error, 'The what-if test failed.')}</p>;
  if (!ranges.data || !original.data || !changed.data) return null;

  const used = new Set(original.data.effects.map((e) => e.feature));
  const difference = changed.data.p_fake - original.data.p_fake;

  return (
    <section aria-label="What if" className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-bold text-gray-900">What if?</h3>
          <p className="text-xs text-gray-600 mt-0.5">
            Move a slider to see how the model reacts. This shows the model&apos;s behaviour, not what causes fake reviews.
            {model !== modelName && ' TabICLv2 is too slow for sliders, so this uses calibrated XGBoost.'}
          </p>
        </div>
        <button
          type="button"
          onClick={() => setChanges({})}
          disabled={Object.keys(changes).length === 0}
          className="text-xs px-3 py-1.5 rounded border border-gray-300 text-gray-700 hover:bg-gray-50 disabled:opacity-40"
        >
          Reset
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-3" aria-live="polite">
        <span className="text-2xl font-bold font-mono text-gray-900">{formatPercent(changed.data.p_fake)}</span>
        <DecisionBadge decision={changed.data.decision} />
        <span className="text-xs text-gray-600">
          {formatPoints(difference)} points from the real product&apos;s {formatPercent(original.data.p_fake)}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-4">
        {SLIDERS.filter((name) => used.has(name)).map((name) => {
          const real = product.features[name];
          const { label, low, high } = ranges.data[name];
          const min = Math.min(low, real);
          const max = Math.max(high, real);
          const value = changes[name] ?? real;
          return (
            <label key={name} className="block text-xs text-gray-800">
              <span className="flex justify-between gap-2">
                <span>{label}</span>
                <span className="font-mono font-semibold">{formatValue(value)}</span>
              </span>
              <input
                type="range"
                min={min}
                max={max}
                step={name === 'n_of_reviews' || name === 'w_degree' ? 1 : (max - min) / 200}
                value={value}
                onChange={(e) => setChanges({ ...changes, [name]: Number(e.target.value) })}
                className="w-full accent-blue-600"
              />
            </label>
          );
        })}
      </div>
    </section>
  );
};
