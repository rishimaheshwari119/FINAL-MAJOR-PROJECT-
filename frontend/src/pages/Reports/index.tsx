import React, { useState, useEffect } from 'react';
import { useApp } from '../../context/AppContext';
import {
  getDashboardOverview,
  getModelMetrics,
  getClusteringDetails,
  getGlobalShap,
} from '../../services/api';
import {
  DashboardOverview,
  ModelMetricRecord,
  ClusteringDetailsResponse,
  GlobalShapResponse,
} from '../../types';
import {
  generateProductPredictionPdf,
  generateModelComparisonPdf,
  generateProjectSummaryPdf,
} from '../../services/pdfReportGenerator';
import {
  FileText,
  Download,
  AlertCircle,
  CheckCircle2,
  FileCode,
  Layers,
  Award,
  Info,
} from 'lucide-react';

export const ReportsPage: React.FC = () => {
  const { lastPrediction } = useApp();

  const [overview, setOverview] = useState<DashboardOverview | null>(null);
  const [metrics, setMetrics] = useState<ModelMetricRecord[]>([]);
  const [clustering, setClustering] = useState<ClusteringDetailsResponse | null>(null);
  const [shapData, setShapData] = useState<GlobalShapResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    const loadReportData = async () => {
      setLoading(true);
      try {
        const [ov, met, cl, sh] = await Promise.allSettled([
          getDashboardOverview(),
          getModelMetrics(),
          getClusteringDetails(),
          getGlobalShap(),
        ]);

        if (ov.status === 'fulfilled') setOverview(ov.value);
        if (met.status === 'fulfilled') setMetrics(met.value || []);
        if (cl.status === 'fulfilled') setClustering(cl.value);
        if (sh.status === 'fulfilled') setShapData(sh.value);
      } catch (err) {
        console.error('Failed to load report data:', err);
      } finally {
        setLoading(false);
      }
    };

    loadReportData();
  }, []);

  // Export CSV for model comparison
  const handleExportMetricsCsv = () => {
    if (metrics.length === 0) return;
    const headers = ['Algorithm', 'Feature Group', 'Evaluation Protocol', 'Accuracy', 'Precision', 'Recall', 'Fake F1', 'ROC-AUC', 'Experiment ID'];
    const rows = metrics.map((m) => [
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
    link.setAttribute('download', `model_comparison_export_${new Date().toISOString().split('T')[0]}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Export raw JSON for project summary
  const handleExportSummaryJson = () => {
    const reportData = {
      project_title: 'Fake Review Detection Using Machine Learning and Network Analysis',
      generated_at: new Date().toISOString(),
      dataset_overview: overview?.dataset_statistics,
      feature_progression: overview?.feature_group_progression,
      clustering_summary: {
        optimal_k: clustering?.optimal_k,
        optimal_silhouette: clustering?.optimal_silhouette,
        k2_profiles: clustering?.k2_profiles,
      },
      shap_attribution: {
        modality_breakdown: shapData?.modality_breakdown,
        top_features: shapData?.features?.slice(0, 10),
      },
      disclaimer: 'Predictions and risk scores are model-based estimates and should not be treated as proof of fraudulent activity.',
    };

    const blob = new Blob([JSON.stringify(reportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `project_summary_data_${new Date().toISOString().split('T')[0]}.json`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-6 max-w-5xl mx-auto">
      {/* Title Card */}
      <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm">
        <h2 className="text-base font-bold text-gray-900">Academic Reports & Document Exports</h2>
        <p className="text-xs text-gray-500 mt-1">
          Generate selectable-text PDF audit reports and export verified experimental data in CSV and JSON formats.
        </p>
      </div>

      {/* 3 Core Report Sections */}
      <div className="grid grid-cols-1 gap-5">
        {/* Report A: Product Prediction Report */}
        <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-4">
          <div className="flex items-start justify-between gap-3 border-b border-gray-100 pb-3">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-md bg-blue-50 text-blue-600 flex items-center justify-center shrink-0">
                <FileText size={18} />
              </div>
              <div>
                <h3 className="text-sm font-bold text-gray-900">A. Product Prediction Audit Report</h3>
                <p className="text-xs text-gray-500">
                  Formatted PDF report for the most recently evaluated product in the Product Checker.
                </p>
              </div>
            </div>

            <span className="text-xs font-mono text-gray-500 bg-gray-50 px-2 py-0.5 rounded border border-gray-200 shrink-0">
              PDF Document
            </span>
          </div>

          {lastPrediction ? (
            <div className="p-3.5 bg-gray-50 rounded-lg border border-gray-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-gray-900">Active Product:</span>
                  <span className="font-mono font-bold text-blue-600">#{lastPrediction.product_ID || 'Evaluated'}</span>
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                      lastPrediction.is_fake_prediction
                        ? 'bg-red-100 text-red-800'
                        : 'bg-emerald-100 text-emerald-800'
                    }`}
                  >
                    {lastPrediction.is_fake_prediction ? 'Fake Review Manipulation' : 'Genuine Profile'}
                  </span>
                </div>
                <div className="text-gray-600">
                  Model: <span className="font-mono">{lastPrediction.model_name}</span> • Risk Score:{' '}
                  <span className="font-bold font-mono text-gray-900">{lastPrediction.risk_score} / 100</span>
                </div>
              </div>

              <button
                onClick={() => generateProductPredictionPdf(lastPrediction)}
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-md text-xs font-medium transition-colors shrink-0"
              >
                <Download size={14} />
                <span>Generate PDF Report</span>
              </button>
            </div>
          ) : (
            <div className="p-4 bg-amber-50/70 border border-amber-200 rounded-lg text-xs text-amber-900 flex items-start gap-2.5">
              <AlertCircle size={16} className="text-amber-600 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold">No active product prediction found in this session.</p>
                <p className="text-amber-800 mt-0.5">
                  To generate this report, navigate to the <strong>Product Checker</strong>, enter a Product ID (e.g., #2168 or #205), click <em>Check Product</em>, and return to this page.
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Report B: Model Comparison Report */}
        <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-4">
          <div className="flex items-start justify-between gap-3 border-b border-gray-100 pb-3">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-md bg-blue-50 text-blue-600 flex items-center justify-center shrink-0">
                <Layers size={18} />
              </div>
              <div>
                <h3 className="text-sm font-bold text-gray-900">B. Model Comparison Benchmark Report</h3>
                <p className="text-xs text-gray-500">
                  Tabulated report comparing all evaluated algorithms with strict separation between Holdout and Historical protocols.
                </p>
              </div>
            </div>

            <span className="text-xs font-mono text-gray-500 bg-gray-50 px-2 py-0.5 rounded border border-gray-200 shrink-0">
              PDF & CSV
            </span>
          </div>

          <div className="p-3.5 bg-gray-50 rounded-lg border border-gray-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
            <div className="text-gray-600 space-y-0.5">
              <p>
                Total benchmark records available: <strong className="text-gray-900 font-mono">{metrics.length}</strong>
              </p>
              <p className="text-[11px] text-gray-500">
                Includes Accuracy, Precision, Recall, Fake F1, and ROC-AUC for Logistic Regression, Random Forest, SVM, XGBoost, LightGBM, and CatBoost.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                onClick={() => generateModelComparisonPdf(metrics)}
                disabled={metrics.length === 0}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white rounded-md text-xs font-medium transition-colors"
              >
                <Download size={14} />
                <span>Generate PDF</span>
              </button>

              <button
                onClick={handleExportMetricsCsv}
                disabled={metrics.length === 0}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-white border border-gray-300 hover:bg-gray-50 text-gray-700 rounded-md text-xs font-medium transition-colors"
              >
                <Download size={14} />
                <span>Export CSV</span>
              </button>
            </div>
          </div>
        </div>

        {/* Report C: Project Summary Report */}
        <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-4">
          <div className="flex items-start justify-between gap-3 border-b border-gray-100 pb-3">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-md bg-blue-50 text-blue-600 flex items-center justify-center shrink-0">
                <Award size={18} />
              </div>
              <div>
                <h3 className="text-sm font-bold text-gray-900">C. Project Executive Summary Report</h3>
                <p className="text-xs text-gray-500">
                  Comprehensive academic report summarizing dataset properties, feature dimensions, clustering results, and TreeSHAP findings.
                </p>
              </div>
            </div>

            <span className="text-xs font-mono text-gray-500 bg-gray-50 px-2 py-0.5 rounded border border-gray-200 shrink-0">
              PDF & JSON
            </span>
          </div>

          <div className="p-3.5 bg-gray-50 rounded-lg border border-gray-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
            <div className="text-gray-600 space-y-0.5">
              <p>
                Dataset: <strong className="text-gray-900">Amazon Electronics (3,327 products, 28 features)</strong>
              </p>
              <p className="text-[11px] text-gray-500">
                Summarizes K-Means k=2 separation (Silhouette: 0.2474) and TreeSHAP modality weights (Network: ~35.4%).
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                onClick={() => generateProjectSummaryPdf(overview, clustering, shapData)}
                disabled={loading}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white rounded-md text-xs font-medium transition-colors"
              >
                <Download size={14} />
                <span>Generate PDF</span>
              </button>

              <button
                onClick={handleExportSummaryJson}
                disabled={loading}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-white border border-gray-300 hover:bg-gray-50 text-gray-700 rounded-md text-xs font-medium transition-colors"
              >
                <FileCode size={14} />
                <span>Export JSON</span>
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Academic Disclaimer Note */}
      <div className="p-4 bg-gray-50 border border-gray-200 rounded-lg text-xs text-gray-600 space-y-1">
        <span className="font-semibold text-gray-900 flex items-center gap-1.5">
          <Info size={14} className="text-blue-600" />
          Academic Integrity & Responsible Use Statement:
        </span>
        <p className="text-[11px] leading-relaxed text-gray-500">
          All reports are generated directly from verified empirical matrices and models. Predictions represent statistical anomaly likelihoods based on topological co-review graphs and behavioral heuristics.
        </p>
      </div>
    </div>
  );
};

