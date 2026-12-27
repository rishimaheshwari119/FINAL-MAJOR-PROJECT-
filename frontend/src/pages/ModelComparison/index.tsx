import React, { useState, useEffect } from 'react';
import { getModelMetrics } from '../../services/api';
import { ModelMetricRecord } from '../../types';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { Download, Filter } from 'lucide-react';
import { formatNumber } from '../../utils/format';
import { featureLabel } from '../../utils/modelNames';
import { SCORE_COLUMNS, algorithmName, byResult, downloadMetricsCsv, isFinalTest, protocolName } from '../../utils/metrics';

const uniqueSorted = (values: string[]) => Array.from(new Set(values.filter(Boolean))).sort();

export const ModelComparisonPage: React.FC = () => {
  const [metrics, setMetrics] = useState<ModelMetricRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedAlgorithm, setSelectedAlgorithm] = useState<string>('all');
  const [selectedFeatureGroup, setSelectedFeatureGroup] = useState<string>('all');
  const [selectedProtocol, setSelectedProtocol] = useState<string>('all');

  // Selected row for details inspector
  const [selectedModel, setSelectedModel] = useState<ModelMetricRecord | null>(null);

  useEffect(() => {
    const fetchMetrics = async () => {
      setLoading(true);
      setError(null);
      try {
        const data = [...(await getModelMetrics())].sort(byResult);
        setMetrics(data);
        setSelectedModel(data[0] ?? null);
      } catch (err) {
        console.error('Failed to load model metrics:', err);
        setError('Failed to load model metrics from backend API.');
      } finally {
        setLoading(false);
      }
    };

    fetchMetrics();
  }, []);

  const filters = [
    { label: 'Algorithm', all: 'All Algorithms', value: selectedAlgorithm, set: setSelectedAlgorithm, valueOf: algorithmName },
    {
      label: 'Feature Group', all: 'All Feature Groups', value: selectedFeatureGroup, set: setSelectedFeatureGroup,
      valueOf: (m: ModelMetricRecord) => m.feature_group && featureLabel(m.feature_group),
    },
    { label: 'Evaluation Protocol', all: 'All Evaluation Protocols', value: selectedProtocol, set: setSelectedProtocol, valueOf: protocolName },
  ];

  const filteredMetrics = metrics.filter((m) => filters.every((f) => f.value === 'all' || f.valueOf(m) === f.value));

  const chartData = filteredMetrics.slice(0, 10).map((m) => ({
    name: `${algorithmName(m)} (${isFinalTest(m) ? 'Final Test' : 'Historical'})`,
    FakeF1: Number(((m.fake_f1 ?? 0) * 100).toFixed(1)),
    ROCAUC: Number(((m.roc_auc ?? 0) * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-bold text-gray-900">Machine Learning Model Comparison</h2>
          <p className="text-xs text-gray-500 mt-1">
            Results of every model we tested, on every feature set.
          </p>
        </div>

        <button
          onClick={() => downloadMetricsCsv(filteredMetrics)}
          disabled={filteredMetrics.length === 0}
          className="inline-flex items-center gap-1.5 px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white rounded-md text-xs font-medium transition-colors self-start sm:self-auto"
        >
          <Download size={14} />
          <span>Export CSV</span>
        </button>
      </div>

      <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
        <div className="flex items-center gap-2 mb-3 text-xs font-semibold text-gray-700 uppercase tracking-wider">
          <Filter size={14} className="text-blue-600" />
          <span>Filters</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {filters.map((f) => {
            const options = uniqueSorted(metrics.map(f.valueOf));
            return (
              <label key={f.label} className="block text-xs font-medium text-gray-600">
                {f.label}
                <select
                  value={f.value}
                  onChange={(e) => f.set(e.target.value)}
                  className="mt-1 w-full px-3 py-1.5 bg-gray-50 border border-gray-300 rounded text-xs text-gray-900 focus:outline-none focus:ring-1 focus:ring-blue-600"
                >
                  <option value="all">{f.all} ({options.length})</option>
                  {options.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              </label>
            );
          })}
        </div>
      </div>

      <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-3">
        <div className="flex items-center justify-between border-b border-gray-100 pb-2">
          <h3 className="text-sm font-bold text-gray-900">
            Model Benchmarks ({filteredMetrics.length} records)
          </h3>
          <span className="text-xs text-gray-400 font-mono">Click any row to inspect details</span>
        </div>

        {loading ? (
          <p className="text-xs text-gray-500 py-8 text-center">Loading model benchmarks from backend...</p>
        ) : error ? (
          <p className="text-xs text-red-600 py-4 text-center">{error}</p>
        ) : filteredMetrics.length === 0 ? (
          <p className="text-xs text-gray-400 py-8 text-center">No models match the selected filter criteria.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-gray-50 text-gray-600 border-b border-gray-200 font-semibold uppercase tracking-wider">
                <tr>
                  <th className="py-2.5 px-3">Algorithm</th>
                  <th className="py-2.5 px-3">Feature Group</th>
                  <th className="py-2.5 px-3">Evaluation Protocol</th>
                  {SCORE_COLUMNS.map(([label]) => (
                    <th key={label} className="py-2.5 px-3 text-right">{label}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100 font-mono">
                {filteredMetrics.map((m, idx) => {
                  const isSelected = selectedModel === m;
                  return (
                    <tr
                      key={idx}
                      onClick={() => setSelectedModel(m)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-blue-50/80 font-medium' : 'hover:bg-gray-50/70'
                      }`}
                    >
                      <td className="py-2.5 px-3 font-sans font-medium text-gray-900">{algorithmName(m)}</td>
                      <td className="py-2.5 px-3 font-sans text-gray-600">{m.feature_group ? featureLabel(m.feature_group) : '—'}</td>
                      <td className="py-2.5 px-3 font-sans text-gray-600 text-[11px]">
                        {protocolName(m)}
                      </td>
                      {SCORE_COLUMNS.map(([label, key]) => (
                        <td
                          key={label}
                          className={`py-2.5 px-3 text-right ${
                            key === 'fake_f1' ? 'font-bold text-blue-600' : key === 'roc_auc' ? 'font-bold text-gray-900' : 'text-gray-700'
                          }`}
                        >
                          {formatNumber(m[key])}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selectedModel && (
        <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-3">
          <div className="border-b border-gray-100 pb-2 flex items-center justify-between">
            <h3 className="text-sm font-bold text-gray-900">Selected Model Details</h3>
            <span className="text-xs font-mono text-gray-500">ID: {selectedModel.experiment_id || 'Not recorded'}</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
            <div className="p-3 bg-gray-50 rounded-lg border border-gray-100">
              <span className="text-[10px] text-gray-500 uppercase font-semibold block">Algorithm & Modality</span>
              <span className="font-bold text-gray-900 font-sans block mt-1">{algorithmName(selectedModel)}</span>
              <span className="text-gray-600 block mt-0.5">Features: {selectedModel.feature_group ? featureLabel(selectedModel.feature_group) : '—'}</span>
            </div>

            <div className="p-3 bg-gray-50 rounded-lg border border-gray-100">
              <span className="text-[10px] text-gray-500 uppercase font-semibold block">Evaluation Protocol</span>
              <span className="font-bold text-gray-900 font-sans block mt-1">
                {protocolName(selectedModel)}
              </span>
            </div>

            <div className="p-3 bg-gray-50 rounded-lg border border-gray-100 space-y-1">
              <span className="text-[10px] text-gray-500 uppercase font-semibold block">Primary Metrics</span>
              <div className="flex justify-between font-mono">
                <span className="text-gray-600">Fake F1:</span>
                <span className="font-bold text-blue-600">
                  {formatNumber(selectedModel.fake_f1)}
                </span>
              </div>
              <div className="flex justify-between font-mono">
                <span className="text-gray-600">ROC-AUC:</span>
                <span className="font-bold text-gray-900">
                  {formatNumber(selectedModel.roc_auc)}
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm">
        <h3 className="text-sm font-bold text-gray-900 mb-1">Fake-class F1 & ROC-AUC Comparison (%)</h3>
        <p className="text-xs text-gray-500 mb-4">
          Direct benchmark comparison across algorithms. Evaluation protocols are identified in parentheses.
        </p>

        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
              <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#4b5563' }} />
              <YAxis domain={[50, 100]} tick={{ fontSize: 11, fill: '#4b5563' }} />
              <Tooltip
                formatter={(val: any) => [`${val}%`]}
                contentStyle={{ backgroundColor: '#fff', border: '1px solid #e5e7eb', borderRadius: '6px', fontSize: '12px' }}
              />
              <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
              <Bar dataKey="FakeF1" name="Fake-Class F1 (%)" fill="#2563eb" radius={[4, 4, 0, 0]} />
              <Bar dataKey="ROCAUC" name="ROC-AUC (%)" fill="#64748b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};

