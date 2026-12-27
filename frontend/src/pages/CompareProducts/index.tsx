import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { checkProduct } from '../../services/api';
import { DecisionBadge } from '../../components/DecisionBadge';
import { errorMessage, formatPercent, formatPoints, formatValue, parseProductId } from '../../utils/format';

const SHOWN = 8;

export const CompareProductsPage: React.FC = () => {
  const [inputs, setInputs] = useState(['2168', '728']);
  const [pair, setPair] = useState([2168, 728]);
  const ids = inputs.map(parseProductId);
  const valid = ids.every((id) => id !== null) && ids[0] !== ids[1];

  const { data, error, isFetching } = useQuery({
    queryKey: ['compare', ...pair],
    queryFn: () => Promise.all(pair.map((id) => checkProduct(id))),
  });

  // Both scores start from the same typical product, so the effect gaps add up to the score gap.
  const [a, b] = data ?? [];
  const other = new Map(b?.prediction.effects.map((e) => [e.feature, e]));
  const rows = (a?.prediction.effects ?? [])
    .map((e) => ({ ...e, otherValue: other.get(e.feature)!.value, gap: e.effect - other.get(e.feature)!.effect }))
    .sort((x, y) => Math.abs(y.gap) - Math.abs(x.gap));
  const restGap = rows.slice(SHOWN).reduce((total, row) => total + row.gap, 0);

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      <form
        className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4"
        onSubmit={(e) => {
          e.preventDefault();
          if (valid) setPair(ids as number[]);
        }}
      >
        <div>
          <h2 className="text-base font-bold text-gray-900">Compare two products</h2>
          <p className="text-xs text-gray-600 mt-1">See which features explain the difference between their scores.</p>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          {['First', 'Second'].map((name, i) => (
            <label key={name} className="text-xs font-semibold text-gray-700">
              {name} product ID
              <input
                value={inputs[i]}
                inputMode="numeric"
                onChange={(e) => setInputs(inputs.map((old, j) => (j === i ? e.target.value : old)))}
                className="block mt-1 w-40 px-3 py-2 bg-gray-50 border border-gray-300 rounded-md text-sm font-mono text-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </label>
          ))}
          <button
            type="submit"
            disabled={!valid || isFetching}
            className="px-5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white text-sm font-medium rounded-md"
          >
            {isFetching ? 'Comparing...' : 'Compare'}
          </button>
        </div>
        {!valid && <p className="text-xs text-red-700">Enter two different product IDs.</p>}
      </form>

      {error && <p role="alert" className="text-sm text-red-700">{errorMessage(error, 'The comparison failed.')}</p>}

      {a && b && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {[a, b].map(({ product, prediction }) => (
              <div key={product.product_ID} className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-2">
                <h3 className="text-sm font-bold text-gray-900">Product #{product.product_ID}</h3>
                <p className="text-3xl font-bold font-mono text-gray-900">{formatPercent(prediction.p_fake)}</p>
                <DecisionBadge decision={prediction.decision} />
                <p className="text-xs text-gray-600">Shown rating {product.displayed_rating.toFixed(2)} ★</p>
                {product.in_training_data && (
                  <p className="text-xs text-amber-800">The model was trained on this product, so its score looks better than it should.</p>
                )}
              </div>
            ))}
          </div>

          <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-3 overflow-x-auto">
            <h3 className="text-sm font-bold text-gray-900">
              What explains the gap of {formatPoints(a.prediction.p_fake - b.prediction.p_fake)} points?
            </h3>
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-gray-500 border-b border-gray-200">
                  <th className="py-2 pr-3 font-semibold">Feature</th>
                  <th className="py-2 px-3 font-semibold text-right">#{a.product.product_ID}</th>
                  <th className="py-2 px-3 font-semibold text-right">#{b.product.product_ID}</th>
                  <th className="py-2 pl-3 font-semibold text-right">Points of the gap</th>
                </tr>
              </thead>
              <tbody>
                {rows.slice(0, SHOWN).map((row) => (
                  <tr key={row.feature} className="border-b border-gray-100 text-gray-800">
                    <td className="py-2 pr-3">{row.label}</td>
                    <td className="py-2 px-3 text-right font-mono">{formatValue(row.value)}</td>
                    <td className="py-2 px-3 text-right font-mono">{formatValue(row.otherValue)}</td>
                    <td className="py-2 pl-3 text-right font-mono font-semibold">{formatPoints(row.gap)}</td>
                  </tr>
                ))}
                <tr className="text-gray-800">
                  <td className="py-2 pr-3" colSpan={3}>{rows.length - SHOWN} other features together</td>
                  <td className="py-2 pl-3 text-right font-mono font-semibold">{formatPoints(restGap)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
};
