import React from 'react';
import { PredictionResponse } from '../types';
import { formatPercent, formatPoints, formatValue } from '../utils/format';

const SHOWN = 8;
const GROUPS = { network: 'Reviewer network', review: 'Review behaviour', image: 'Images' };

/** Why the model gave this score: how far each feature moved it from a typical product's score. */
export const EffectBars: React.FC<{ prediction: PredictionResponse }> = ({ prediction }) => {
  const { effects, p_typical, p_fake } = prediction;
  const shown = effects.slice(0, SHOWN);
  const rest = effects.slice(SHOWN);
  const sum = (items: typeof effects) => items.reduce((total, e) => total + e.effect, 0);
  const largest = Math.max(...effects.map((e) => Math.abs(e.effect)), 0.001);
  const rows = [
    ...shown.map((e) => ({ ...e, detail: `${formatValue(e.value)}, typical ${formatValue(e.typical_value)}` })),
    ...(rest.length ? [{ feature: 'rest', label: `${rest.length} other features together`, effect: sum(rest), detail: '' }] : []),
  ];
  const scale = Math.max(largest, Math.abs(sum(rest)));

  return (
    <section aria-label="Why this score" className="space-y-3">
      <div>
        <h4 className="text-sm font-bold text-gray-900">Why this score?</h4>
        <p className="text-xs text-gray-600 mt-0.5">
          A typical product scores {formatPercent(p_typical)}. This one scores {formatPercent(p_fake)}. Red bars pushed it
          towards fake, green bars towards genuine, in percentage points.
        </p>
      </div>
      <ul className="space-y-1.5">
        {rows.map((row) => (
          <li key={row.feature} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_3.5rem] items-center gap-3 text-xs">
            <span className="text-gray-800">
              {row.label}
              {row.detail && <span className="block text-gray-500">{row.detail}</span>}
            </span>
            <span className="relative h-4 bg-gray-50 rounded" aria-hidden="true">
              <span className="absolute inset-y-0 left-1/2 w-px bg-gray-300" />
              <span
                className={`absolute inset-y-0 rounded-sm ${row.effect > 0 ? 'left-1/2 bg-red-500' : 'right-1/2 bg-emerald-500'}`}
                style={{ width: `${(Math.abs(row.effect) / scale) * 50}%` }}
              />
            </span>
            <span className="text-right font-mono font-semibold text-gray-900">{formatPoints(row.effect)}</span>
          </li>
        ))}
      </ul>
      <p className="text-xs text-gray-600">
        By type:{' '}
        {Object.entries(GROUPS)
          .map(([group, label]) => [label, effects.filter((e) => e.group === group)] as const)
          .filter(([, items]) => items.length > 0)
          .map(([label, items]) => `${label} ${formatPoints(sum(items))}`)
          .join(' · ')}
      </p>
    </section>
  );
};
