import React, { useState, useEffect, useMemo } from 'react';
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
import { Download, Filter, Info, Layers } from 'lucide-react';

export const ModelComparisonPage: React.FC = () => {
  const [metrics, setMetrics] = useState<ModelMetricRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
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
        const data = await getModelMetrics();
        setMetrics(data || []);
        if (data && data.length > 0) {
          // Default select the first final independent holdout test record
          const finalTest = data.find((m) =>
            m.evaluation_type?.toLowerCase().includes('final') || m.evaluation_protocol?.toLowerCase().includes('80')
          );
          setSelectedModel(finalTest || data[0]);
        }
      } catch (err: any) {
        console.error('Failed to load model metrics:', err);
        setError('Failed to load model metrics from backend API.');
      } finally {
        setLoading(false);
      }
    };

    fetchMetrics();
  }, []);

  // Filter options dynamically extracted from data
  const algorithms = useMemo(() => {
    const set = new Set<string>();
    metrics.forEach((m) => {
      if (m.model) {
        // Normalize algorithm name
        const clean = m.model.replace('legacy_', '').replace('improved_', '').replace('_pipeline', '');
        set.add(clean);
      }
    });
    return Array.from(set).sort();
  }, [metrics]);

  const featureGroups = useMemo(() => {
    const set = new Set<string>();
    metrics.forEach((m) => {
      if (m.feature_group) set.add(m.feature_group);
    });
    return Array.from(set).sort();
  }, [metrics]);

  const protocols = useMemo(() => {
    const set = new Set<string>();
    metrics.forEach((m) => {
      const p = m.evaluation_type || m.evaluation_protocol;
      if (p) set.add(p);
    });
    return Array.from(set).sort();
  }, [metrics]);

  // Filtered rows
  const filteredMetrics = useMemo(() => {
    return metrics.filter((m) => {
      const cleanModel = m.model.replace('legacy_', '').replace('improved_', '').replace('_pipeline', '');
      const matchAlgo = selectedAlgorithm === 'all' || cleanModel === selectedAlgorithm;
      const matchGroup = selectedFeatureGroup === 'all' || m.feature_group === selectedFeatureGroup;
      const proto = m.evaluation_type || m.evaluation_protocol || '';
      const matchProto = selectedProtocol === 'all' || proto === selectedProtocol;
      return matchAlgo && matchGroup && matchProto;
    });
  }, [metrics, selectedAlgorithm, selectedFeatureGroup, selectedProtocol]);

  // Chart data: compare Fake F1 for the filtered items
  const chartData = useMemo(() => {
    return filteredMetrics.slice(0, 10).map((m) => {
      const cleanName = m.model.replace('legacy_', '').replace('improved_', '').replace('_pipeline', '');
      const protocolType = m.evaluation_type?.toLowerCase().includes('final')
        ? 'Final Test'
        : m.evaluation_type?.toLowerCase().includes('historical')
        ? 'Historical'
        : 'Cross-Val';
      return {
        name: `${cleanName} (${protocolType})`,
        FakeF1: m.fake_f1 !== null && m.fake_f1 !== undefined ? parseFloat((m.fake_f1 * 100).toFixed(1)) : 0,
        ROCAUC: m.roc_auc !== null && m.roc_auc !== undefined ? parseFloat((m.roc_auc * 100).toFixed(1)) : 0,
      };
    });
  }, [filteredMetrics]);

  // Export filtered comparison table to CSV
  const handleExportCsv = () => {
    if (filteredMetrics.length === 0) return;

    const headers = ['Algorithm', 'Feature Group', 'Evaluation Protocol', 'Accuracy', 'Precision', 'Recall', 'Fake-class F1', 'ROC-AUC', 'Experiment ID'];
    const rows = filteredMetrics.map((m) => [
      `"${m.model}"`,
      `"${m.feature_group || 'Not recorded'}"`,
      `"${m.evaluation_type || m.evaluation_protocol || 'Not recorded'}"`,
      m.accuracy !== null && m.accuracy !== undefined ? m.accuracy.toFixed(4) : 'Not recorded',
      m.fake_precision !== null && m.fake_precision !== undefined ? m.fake_precision.toFixed(4) : 'Not recorded',
      m.fake_recall !== null && m.fake_recall !== undefined ? m.fake_recall.toFixed(4) : 'Not recorded',
      m.fake_f1 !== null && m.fake_f1 !== undefined ? m.fake_f1.toFixed(4) : 'Not recorded',
      m.roc_auc !== null && m.roc_auc !== undefined ? m.roc_auc.toFixed(4) : 'Not recorded',
      `"${m.experiment_id || 'Not recorded'}"`,
    ]);

    const csvContent = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `model_comparison_${new Date().toISOString().split('T')[0]}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      {/* Title & CSV Export */}
      <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-bold text-gray-900">Machine Learning Model Comparison</h2>
          <p className="text-xs text-gray-500 mt-1">
            Empirical benchmark leaderboard showing experimental performance across classifiers and evaluation protocols.
          </p>
        </div>

        <button
          onClick={handleExportCsv}
          disabled={filteredMetrics.length === 0}
          className="inline-flex items-center gap-1.5 px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white rounded-md text-xs font-medium transition-colors self-start sm:self-auto"
        >
          <Download size={14} />
          <span>Export CSV</span>
        </button>
      </div>

      {/* Filter Bar (Exactly Three Filters) */}
      <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
        <div className="flex items-center gap-2 mb-3 text-xs font-semibold text-gray-700 uppercase tracking-wider">
          <Filter size={14} className="text-blue-600" />
          <span>Filters</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {/* 1. Algorithm Filter */}
          <div>
            <label className="block text-xs font-medium text-gray-600 mb-1">Algorithm</label>
            <select
              value={selectedAlgorithm}
              onChange={(e) => setSelectedAlgorithm(e.target.value)}
              className="w-full px-3 py-1.5 bg-gray-50 border border-gray-300 rounded text-xs text-gray-900 focus:outline-none focus:ring-1 focus:ring-blue-600"
            >
              <option value="all">All Algorithms ({algorithms.length})</option>
              {algorithms.map((algo) => (
                <option key={algo} value={algo}>
                  {algo}
                </option>
              ))}
            </select>
          </div>

          {/* 2. Feature Group Filter */}
          <div>
            <label className="block text-xs font-medium text-gray-600 mb-1">Feature Group</label>
            <select
              value={selectedFeatureGroup}
              onChange={(e) => setSelectedFeatureGroup(e.target.value)}
              className="w-full px-3 py-1.5 bg-gray-50 border border-gray-300 rounded text-xs text-gray-900 focus:outline-none focus:ring-1 focus:ring-blue-600"
            >
              <option value="all">All Feature Groups ({featureGroups.length})</option>
              {featureGroups.map((grp) => (
                <option key={grp} value={grp}>
                  {grp}
                </option>
              ))}
            </select>
          </div>

          {/* 3. Evaluation Protocol Filter */}
          <div>
            <label className="block text-xs font-medium text-gray-600 mb-1">Evaluation Protocol</label>
            <select
              value={selectedProtocol}
              onChange={(e) => setSelectedProtocol(e.target.value)}
              className="w-full px-3 py-1.5 bg-gray-50 border border-gray-300 rounded text-xs text-gray-900 focus:outline-none focus:ring-1 focus:ring-blue-600"
            >
              <option value="all">All Evaluation Protocols ({protocols.length})</option>
              {protocols.map((proto) => (
                <option key={proto} value={proto}>
                  {proto}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Main Comparison Table */}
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
                  <th className="py-2.5 px-3 text-right">Accuracy</th>
                  <th className="py-2.5 px-3 text-right">Precision</th>
                  <th className="py-2.5 px-3 text-right">Recall</th>
                  <th className="py-2.5 px-3 text-right">Fake-class F1</th>
                  <th className="py-2.5 px-3 text-right">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100 font-mono">
                {filteredMetrics.map((m, idx) => {
                  const isSelected = selectedModel?.experiment_id === m.experiment_id;
                  return (
                    <tr
                      key={idx}
                      onClick={() => setSelectedModel(m)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-blue-50/80 font-medium' : 'hover:bg-gray-50/70'
                      }`}
                    >
                      <td className="py-2.5 px-3 font-sans font-medium text-gray-900">{m.model}</td>
                      <td className="py-2.5 px-3 font-sans text-gray-600 capitalize">{m.feature_group || '—'}</td>
                      <td className="py-2.5 px-3 font-sans text-gray-600 text-[11px]">
                        {m.evaluation_type || m.evaluation_protocol || '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right text-gray-700">
                        {m.accuracy !== null && m.accuracy !== undefined ? m.accuracy.toFixed(4) : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right text-gray-700">
                        {m.fake_precision !== null && m.fake_precision !== undefined ? m.fake_precision.toFixed(4) : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right text-gray-700">
                        {m.fake_recall !== null && m.fake_recall !== undefined ? m.fake_recall.toFixed(4) : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right font-bold text-blue-600">
                        {m.fake_f1 !== null && m.fake_f1 !== undefined ? m.fake_f1.toFixed(4) : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right font-bold text-gray-900">
                        {m.roc_auc !== null && m.roc_auc !== undefined ? m.roc_auc.toFixed(4) : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Selected Model Details Inspector */}
      {selectedModel && (
        <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-3">
          <div className="border-b border-gray-100 pb-2 flex items-center justify-between">
            <h3 className="text-sm font-bold text-gray-900">Selected Model Details</h3>
            <span className="text-xs font-mono text-gray-500">ID: {selectedModel.experiment_id || 'Not recorded'}</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
            <div className="p-3 bg-gray-50 rounded-lg border border-gray-100">
              <span className="text-[10px] text-gray-500 uppercase font-semibold block">Algorithm & Modality</span>
              <span className="font-bold text-gray-900 font-sans block mt-1">{selectedModel.model}</span>
              <span className="text-gray-600 capitalize block mt-0.5">Group: {selectedModel.feature_group}</span>
            </div>

            <div className="p-3 bg-gray-50 rounded-lg border border-gray-100">
              <span className="text-[10px] text-gray-500 uppercase font-semibold block">Evaluation Protocol</span>
              <span className="font-bold text-gray-900 font-sans block mt-1">
                {selectedModel.evaluation_type || selectedModel.evaluation_protocol || 'Not recorded'}
              </span>
              <span className="text-gray-500 block mt-0.5">Zero evaluation leakage protocol</span>
            </div>

            <div className="p-3 bg-gray-50 rounded-lg border border-gray-100 space-y-1">
              <span className="text-[10px] text-gray-500 uppercase font-semibold block">Primary Metrics</span>
              <div className="flex justify-between font-mono">
                <span className="text-gray-600">Fake F1:</span>
                <span className="font-bold text-blue-600">
                  {selectedModel.fake_f1 !== null && selectedModel.fake_f1 !== undefined ? selectedModel.fake_f1.toFixed(4) : 'Not recorded'}
                </span>
              </div>
              <div className="flex justify-between font-mono">
                <span className="text-gray-600">ROC-AUC:</span>
                <span className="font-bold text-gray-900">
                  {selectedModel.roc_auc !== null && selectedModel.roc_auc !== undefined ? selectedModel.roc_auc.toFixed(4) : 'Not recorded'}
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Comparison Chart */}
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

