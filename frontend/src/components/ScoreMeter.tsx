import React from 'react';
import { Decision } from '../types';
import { formatPercent } from '../utils/format';

const COLORS = {
  FAKE: { text: 'text-red-700', bar: 'bg-red-500' },
  GENUINE: { text: 'text-emerald-700', bar: 'bg-emerald-500' },
  REVIEW: { text: 'text-amber-700', bar: 'bg-amber-500' },
};

/** The fake score as a large number and a bar from genuine to fake. */
export const ScoreMeter: React.FC<{ score: number; decision: Decision }> = ({ score, decision }) => (
  <div>
    <p className="flex items-baseline gap-2">
      <span className={`text-4xl font-bold tracking-tight tabular-nums ${COLORS[decision].text}`}>{formatPercent(score)}</span>
      <span className="text-sm text-gray-500">fake score</span>
    </p>
    <div className="relative mt-3 h-2.5 rounded-full bg-gray-100" aria-hidden="true">
      <div
        className={`h-full rounded-full transition-[width] duration-500 ${COLORS[decision].bar}`}
        style={{ width: `${Math.max(score * 100, 1.5)}%` }}
      />
      <span className="absolute -inset-y-1 left-1/2 w-0.5 rounded bg-gray-400" />
    </div>
    <div className="mt-1.5 flex justify-between text-xs text-gray-500" aria-hidden="true">
      <span>Genuine</span>
      <span>50%</span>
      <span>Fake</span>
    </div>
  </div>
);
