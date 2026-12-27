import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowLeftRight, Star } from 'lucide-react';
import { checkProduct } from '../../services/api';
import { DecisionBadge } from '../../components/DecisionBadge';
import { ScoreMeter } from '../../components/ScoreMeter';
import { errorMessage, formatPoints, formatValue, parseProductId } from '../../utils/format';

const SHOWN = 8;
const CLOSE = 0.05; // scores this near each other count as about the same
const EXAMPLES = [[2168, 728], [1080, 728], [1452, 1174]];

export const CompareProductsPage: React.FC = () => {
  const [inputs, setInputs] = useState(['2168', '728']);
  const [pair, setPair] = useState([2168, 728]);
  const ids = inputs.map(parseProductId);
  const valid = ids.every((id) => id !== null) && ids[0] !== ids[1];
  const show = (next: number[]) => {
    setInputs(next.map(String));
    setPair(next);
  };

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
  const scale = Math.max(...rows.slice(0, SHOWN).map((row) => Math.abs(row.gap)), Math.abs(restGap), 0.001);
  const difference = a && b ? a.prediction.p_fake - b.prediction.p_fake : 0;

  const summary = () => {
    if (Math.abs(difference) < CLOSE) {
      return 'Both products get almost the same score. The differences below largely cancel each other out.';
    }
    const [high, low] = difference > 0 ? [a, b] : [b, a];
    const reason = rows.find((row) => row.gap * difference > 0);
    return `Product #${high.product.product_ID} looks riskier than #${low.product.product_ID}.${
      reason ? ` The main reason: ${reason.label.toLowerCase()}.` : ''
    }`;
  };

  const gapBar = (gap: number) => (
    <span className="relative block h-3 w-full min-w-[8rem] rounded-full bg-gray-100" aria-hidden="true">
      <span
        className={`absolute inset-y-0 ${gap > 0 ? 'right-1/2 rounded-l-full bg-blue-500' : 'left-1/2 rounded-r-full bg-orange-500'}`}
        style={{ width: `${(Math.abs(gap) / scale) * 50}%` }}
      />
      <span className="absolute -inset-y-0.5 left-1/2 w-px bg-gray-400" />
    </span>
  );

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      <form
        className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4"
        onSubmit={(e) => {
          e.preventDefault();
          if (valid) setPair(ids as number[]);
        }}
      >
        <div>
          <h2 className="text-lg font-bold text-gray-900">Compare two products</h2>
          <p className="text-sm text-gray-600 mt-1">See which one looks riskier, and why.</p>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          {['First', 'Second'].map((name, i) => (
            <React.Fragment key={name}>
              {i === 1 && (
                <button
                  type="button"
                  aria-label="Swap the two products"
                  disabled={!valid}
                  onClick={() => show([ids[1]!, ids[0]!])}
                  className="mb-0.5 p-2.5 rounded-full border border-gray-200 text-gray-500 hover:bg-gray-50 hover:text-blue-600 disabled:opacity-40"
                >
                  <ArrowLeftRight size={16} />
                </button>
              )}
              <label className="text-sm font-medium text-gray-700">
                <span className="flex items-center gap-1.5">
                  <span className={`w-2.5 h-2.5 rounded-full ${i ? 'bg-orange-500' : 'bg-blue-500'}`} />
                  {name} product ID
                </span>
                <input
                  value={inputs[i]}
                  inputMode="numeric"
                  onChange={(e) => setInputs(inputs.map((old, j) => (j === i ? e.target.value : old)))}
                  className="block mt-1.5 w-40 px-3.5 py-2.5 bg-white border border-gray-300 rounded-md text-base tabular-nums text-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
                />
              </label>
            </React.Fragment>
          ))}
          <button
            type="submit"
            disabled={!valid || isFetching}
            className="px-6 py-3 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white text-sm font-semibold rounded-md transition-colors"
          >
            {isFetching ? 'Comparing...' : 'Compare'}
          </button>
        </div>
        {!valid && <p className="text-sm text-red-700">Enter two different product IDs.</p>}
        <div className="flex flex-wrap items-center gap-2 text-sm text-gray-500">
          Try:
          {EXAMPLES.map((example) => (
            <button
              key={example.join()}
              type="button"
              onClick={() => show(example)}
              className="px-3 py-1 rounded-full bg-gray-100 hover:bg-blue-50 hover:text-blue-700 text-gray-700 tabular-nums transition-colors"
            >
              {example[0]} and {example[1]}
            </button>
          ))}
        </div>
      </form>

      {error && (
        <p role="alert" className="p-4 bg-red-50 border border-red-200 rounded-lg text-sm text-red-800">
          {errorMessage(error, 'The comparison failed.')}
        </p>
      )}

      {a && b && (
        <div className={`space-y-6 transition-opacity ${isFetching ? 'opacity-50' : ''}`}>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {[a, b].map(({ product, prediction }, i) => (
              <div
                key={product.product_ID}
                className={`bg-white border border-gray-200 border-t-4 rounded-lg p-6 shadow-sm space-y-5 ${i ? 'border-t-orange-500' : 'border-t-blue-500'}`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h3 className="text-lg font-bold text-gray-900">Product #{product.product_ID}</h3>
                    <p className="mt-1 flex items-center gap-1 text-sm text-gray-600">
                      <Star size={14} className="fill-amber-400 text-amber-400" />
                      {product.displayed_rating.toFixed(2)} shown to buyers
                    </p>
                  </div>
                  <DecisionBadge decision={prediction.decision} />
                </div>
                <ScoreMeter score={prediction.p_fake} decision={prediction.decision} />
              </div>
            ))}
          </div>

          <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4 overflow-x-auto">
            <div>
              <h3 className="text-base font-bold text-gray-900">What explains the gap of {formatPoints(difference)} points?</h3>
              <p className="text-sm text-gray-600 mt-1">{summary()}</p>
            </div>
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-gray-500 border-b border-gray-200">
                  <th className="py-2.5 pr-3 font-medium">Feature</th>
                  <th className="py-2.5 px-3 font-medium text-right">#{a.product.product_ID}</th>
                  <th className="py-2.5 px-3 font-medium text-right">#{b.product.product_ID}</th>
                  <th className="py-2.5 px-3 font-medium w-1/3">
                    <span className="flex justify-between gap-2">
                      <span>#{a.product.product_ID} riskier</span>
                      <span>#{b.product.product_ID} riskier</span>
                    </span>
                  </th>
                  <th className="py-2.5 pl-3 font-medium text-right">Points</th>
                </tr>
              </thead>
              <tbody className="tabular-nums">
                {rows.slice(0, SHOWN).map((row) => (
                  <tr key={row.feature} className="border-b border-gray-100 text-gray-800 hover:bg-gray-50">
                    <td className="py-3 pr-3">{row.label}</td>
                    <td className="py-3 px-3 text-right">{formatValue(row.value)}</td>
                    <td className="py-3 px-3 text-right">{formatValue(row.otherValue)}</td>
                    <td className="py-3 px-3">{gapBar(row.gap)}</td>
                    <td className="py-3 pl-3 text-right font-semibold">{formatPoints(row.gap)}</td>
                  </tr>
                ))}
                {rows.length > SHOWN && (
                  <tr className="text-gray-600">
                    <td className="py-3 pr-3" colSpan={3}>{rows.length - SHOWN} other features together</td>
                    <td className="py-3 px-3">{gapBar(restGap)}</td>
                    <td className="py-3 pl-3 text-right font-semibold">{formatPoints(restGap)}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
