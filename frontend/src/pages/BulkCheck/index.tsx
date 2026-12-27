import React, { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Download, Upload } from 'lucide-react';
import { getBulkSample, predictBulk } from '../../services/api';
import { DecisionBadge } from '../../components/DecisionBadge';
import { BulkResponse } from '../../types';
import { errorMessage, formatPercent } from '../../utils/format';
import { downloadFile, today } from '../../utils/metrics';

const MAX_BYTES = 5_000_000;
const SHOWN = 100;

function downloadResults({ results }: BulkResponse): void {
  // Quote text, and stop a spreadsheet from running an ID that looks like a formula.
  const cell = (text: string) => `"${text.replace(/^(?=[=+\-@\t\r])/, "'").replace(/"/g, '""')}"`;
  const lines = results.map((r) => [r.rank, cell(r.product_ID), r.p_fake, r.decision, cell(r.main_reason ?? '')].join(','));
  downloadFile(['rank,product_ID,p_fake,decision,main_reason', ...lines].join('\n'), 'text/csv;charset=utf-8;', `bulk_check_${today()}.csv`);
}

export const BulkCheckPage: React.FC = () => {
  const [source, setSource] = useState('');
  const check = useMutation({
    mutationFn: async (file: File | null) => {
      setSource(file?.name ?? '25 sample products');
      if (file && file.size > MAX_BYTES) throw new Error('This file is larger than 5 MB.');
      return predictBulk(file ? await file.text() : (await getBulkSample()).csv);
    },
  });
  const sampleFile = useMutation({
    mutationFn: async () => downloadFile((await getBulkSample()).csv, 'text/csv;charset=utf-8;', 'bulk_check_sample.csv'),
  });
  const { data } = check;
  const count = (decision: string) => data?.results.filter((r) => r.decision === decision).length ?? 0;
  const error = check.error || sampleFile.error;

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4">
        <div>
          <h2 className="text-lg font-bold text-gray-900">Check many products at once</h2>
          <p className="text-sm text-gray-600 mt-1">
            Upload a CSV with one product per row and the 28 feature columns (up to 5,000 rows). You get them back ranked by
            risk. A <span className="font-mono">product_ID</span> column is optional.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium rounded-md cursor-pointer focus-within:ring-2 focus-within:ring-offset-2 focus-within:ring-blue-600">
            <Upload size={15} /> Upload CSV
            <input
              type="file"
              accept=".csv,text/csv"
              className="sr-only"
              disabled={check.isPending}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) check.mutate(file);
                e.target.value = ''; // lets the same file be chosen again
              }}
            />
          </label>
          <button type="button" onClick={() => check.mutate(null)} disabled={check.isPending} className="px-4 py-2 text-sm rounded-md border border-gray-300 text-gray-700 hover:bg-gray-50 disabled:opacity-50">
            Try 25 sample products
          </button>
          <button type="button" onClick={() => sampleFile.mutate()} className="inline-flex items-center gap-1.5 text-sm text-blue-700 hover:underline">
            <Download size={14} /> Sample CSV
          </button>
        </div>
        {check.isPending && <p className="text-xs text-gray-600">Checking {source}...</p>}
        {error && <p role="alert" className="text-sm text-red-700">{errorMessage(error, 'The check failed.')}</p>}
      </div>

      {data && !check.isPending && (
        <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4 overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-gray-900">
              <strong>{data.results.length} products</strong> from {source}: {count('FAKE')} likely fake, {count('REVIEW')} need
              human review, {count('GENUINE')} likely genuine.
            </p>
            <button type="button" onClick={() => downloadResults(data)} className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded border border-gray-300 text-gray-700 hover:bg-gray-50">
              <Download size={13} /> Download results
            </button>
          </div>
          {data.skipped.length > 0 && (
            <p className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900">
              Skipped {data.skipped.length} rows with a missing or non-numeric value:{' '}
              {data.skipped.slice(0, 5).map((s) => `line ${s.row} (${s.columns.slice(0, 3).join(', ')})`).join('; ')}
              {data.skipped.length > 5 && '...'}
            </p>
          )}
          <table className="w-full text-sm tabular-nums">
            <thead>
              <tr className="text-left text-gray-500 border-b border-gray-200">
                {['Rank', 'Product', 'Fake score', 'Decision', 'Main reason for risk'].map((h) => (
                  <th key={h} className="py-2.5 pr-4 font-semibold">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.results.slice(0, SHOWN).map((r) => (
                <tr key={r.rank} className="border-b border-gray-100 text-gray-800">
                  <td className="py-2.5 pr-4 font-mono">{r.rank}</td>
                  <td className="py-2.5 pr-4 font-mono">{r.product_ID}</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold">{formatPercent(r.p_fake)}</td>
                  <td className="py-2.5 pr-4"><DecisionBadge decision={r.decision} /></td>
                  <td className="py-2.5 pr-4">{r.main_reason ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {data.results.length > SHOWN && (
            <p className="text-xs text-gray-600">Showing the {SHOWN} riskiest. The download has all {data.results.length}.</p>
          )}
        </div>
      )}
    </div>
  );
};
