import React, { useState, useEffect } from 'react';
import {
  getClusteringDetails,
  getGlobalShap,
} from '../../services/api';
import {
  ClusteringDetailsResponse,
  GlobalShapResponse,
} from '../../types';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
} from 'recharts';
import { Boxes, Sparkles } from 'lucide-react';

export const ClusteringExplainabilityPage: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'clustering' | 'shap'>('clustering');

  const [clustering, setClustering] = useState<ClusteringDetailsResponse | null>(null);
  const [loadingClustering, setLoadingClustering] = useState<boolean>(true);

  const [shapData, setShapData] = useState<GlobalShapResponse | null>(null);
  const [loadingShap, setLoadingShap] = useState<boolean>(true);

  useEffect(() => {
    const fetchClustering = async () => {
      try {
        const res = await getClusteringDetails();
        setClustering(res);
      } catch (err) {
        console.error('Failed to load clustering details:', err);
      } finally {
        setLoadingClustering(false);
      }
    };

    const fetchShap = async () => {
      try {
        const res = await getGlobalShap();
        setShapData(res);
      } catch (err) {
        console.error('Failed to load SHAP details:', err);
      } finally {
        setLoadingShap(false);
      }
    };

    fetchClustering();
    fetchShap();
  }, []);

  const sweepChartData = (clustering?.sweep_metrics || []).map((s) => ({
    k: `k=${s.k}`,
    silhouette: parseFloat((s.silhouette * 100).toFixed(1)),
  }));

  const topShapChartData = (shapData?.features || []).slice(0, 10).map((f) => ({
    feature: f.feature,
    importance: parseFloat(f.percent_importance.toFixed(1)),
    group: f.modality,
  }));

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm">
        <h2 className="text-base font-bold text-gray-900">Clustering & SHAP Explainability</h2>
        <p className="text-xs text-gray-500 mt-1">
          How products group together, and which features matter most to the model.
        </p>

        <div className="flex border-b border-gray-200 mt-4 space-x-6 text-sm">
          <button
            onClick={() => setActiveTab('clustering')}
            className={`pb-3 font-semibold text-xs uppercase tracking-wider transition-colors border-b-2 flex items-center gap-1.5 ${
              activeTab === 'clustering'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-gray-500 hover:text-gray-900'
            }`}
          >
            <Boxes size={14} />
            <span>Clustering</span>
          </button>

          <button
            onClick={() => setActiveTab('shap')}
            className={`pb-3 font-semibold text-xs uppercase tracking-wider transition-colors border-b-2 flex items-center gap-1.5 ${
              activeTab === 'shap'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-gray-500 hover:text-gray-900'
            }`}
          >
            <Sparkles size={14} />
            <span>Explainability (SHAP)</span>
          </button>
        </div>
      </div>

      {activeTab === 'clustering' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
              <span className="text-xs text-gray-500 uppercase font-semibold">Selected K</span>
              <div className="text-2xl font-bold font-mono text-gray-900 mt-2">
                k = {clustering?.optimal_k ?? '—'}
              </div>
              <span className="text-xs text-gray-500 mt-1 block">Optimal cluster count</span>
            </div>

            <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
              <span className="text-xs text-gray-500 uppercase font-semibold">Silhouette Score</span>
              <div className="text-2xl font-bold font-mono text-blue-600 mt-2">
                {clustering?.optimal_silhouette ? clustering.optimal_silhouette.toFixed(4) : '—'}
              </div>
              <span className="text-xs text-gray-500 mt-1 block">Global maximum separation</span>
            </div>

            <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
              <span className="text-xs text-gray-500 uppercase font-semibold">Cluster 0 Fake Prevalence</span>
              <div className="text-2xl font-bold font-mono text-emerald-600 mt-2">
                {clustering?.k2_profiles?.[0]
                  ? `${(clustering.k2_profiles[0].ground_truth_fake_prevalence * 100).toFixed(1)}%`
                  : '—'}
              </div>
              <span className="text-xs text-gray-500 mt-1 block">{clustering?.k2_profiles?.[0]?.n_products.toLocaleString() ?? '—'} products, lower co-review degree</span>
            </div>

            <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
              <span className="text-xs text-gray-500 uppercase font-semibold">Cluster 1 Fake Prevalence</span>
              <div className="text-2xl font-bold font-mono text-red-600 mt-2">
                {clustering?.k2_profiles?.[1]
                  ? `${(clustering.k2_profiles[1].ground_truth_fake_prevalence * 100).toFixed(1)}%`
                  : '—'}
              </div>
              <span className="text-xs text-gray-500 mt-1 block">{clustering?.k2_profiles?.[1]?.n_products.toLocaleString() ?? '—'} products, higher co-review degree</span>
            </div>
          </div>

          <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-3">
            <h3 className="text-sm font-bold text-gray-900">Optimal K=2 Partitioning Profiles</h3>
            {loadingClustering ? (
              <p className="text-xs text-gray-500 py-6 text-center">Loading clustering profiles from backend...</p>
            ) : (
              <div className="border border-gray-200 rounded-lg overflow-hidden">
                <table className="w-full text-left text-xs">
                  <thead className="bg-gray-50 text-gray-600 border-b border-gray-200 font-semibold uppercase tracking-wider">
                    <tr>
                      <th className="py-2.5 px-3">Cluster</th>
                      <th className="py-2.5 px-3 text-right">Size (Products)</th>
                      <th className="py-2.5 px-3 text-right">Population Share</th>
                      <th className="py-2.5 px-3 text-right">Ground-Truth Fake Prevalence</th>
                      <th className="py-2.5 px-3">Profile Characterization</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100 font-mono">
                    {clustering?.k2_profiles && clustering.k2_profiles.length > 0 ? (
                      clustering.k2_profiles.map((p, idx) => (
                        <tr key={idx} className="hover:bg-gray-50/50">
                          <td className="py-2.5 px-3 font-sans font-bold text-gray-900">Cluster {p.cluster_ID}</td>
                          <td className="py-2.5 px-3 text-right text-gray-800">{p.n_products.toLocaleString()}</td>
                          <td className="py-2.5 px-3 text-right text-gray-600">
                            {(p.share_of_total * 100).toFixed(1)}%
                          </td>
                          <td
                            className={`py-2.5 px-3 text-right font-bold ${
                              p.ground_truth_fake_prevalence > 0.5 ? 'text-red-600' : 'text-emerald-600'
                            }`}
                          >
                            {(p.ground_truth_fake_prevalence * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 px-3 font-sans text-gray-700">
                            {p.cluster_ID === 1
                              ? 'High co-review density, elevated 5-star rating velocity (Anomalous)'
                              : 'Normal organic review distribution with low co-review degree (Baseline)'}
                          </td>
                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td colSpan={5} className="py-4 text-center text-gray-400">Loading cluster profiles...</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm">
            <h3 className="text-sm font-bold text-gray-900 mb-1">K-Means Silhouette Score Sweep (k = 2 to 20)</h3>
            <p className="text-xs text-gray-500 mb-4">Cluster separation peaks at k=2, isolating anomalous fraud clusters without ground-truth supervision.</p>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sweepChartData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
                  <XAxis dataKey="k" tick={{ fontSize: 11, fill: '#4b5563' }} />
                  <YAxis domain={[10, 30]} tick={{ fontSize: 11, fill: '#4b5563' }} />
                  <Tooltip
                    formatter={(val: any) => [`${val}%`, 'Silhouette Score']}
                    contentStyle={{ backgroundColor: '#fff', border: '1px solid #e5e7eb', borderRadius: '6px', fontSize: '12px' }}
                  />
                  <Line type="monotone" dataKey="silhouette" stroke="#2563eb" strokeWidth={2} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'shap' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
              <span className="text-xs text-gray-500 uppercase font-semibold">Review Dynamics Contribution</span>
              <div className="text-2xl font-bold font-mono text-gray-900 mt-2">
                {shapData?.modality_breakdown?.review ? `${shapData.modality_breakdown.review.toFixed(1)}%` : '—'}
              </div>
              <span className="text-xs text-gray-500 mt-1 block">Rating velocities & text properties</span>
            </div>

            <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
              <span className="text-xs text-gray-500 uppercase font-semibold">Network Contribution</span>
              <div className="text-2xl font-bold font-mono text-blue-600 mt-2">
                {shapData?.modality_breakdown?.network ? `${shapData.modality_breakdown.network.toFixed(1)}%` : '—'}
              </div>
              <span className="text-xs text-gray-500 mt-1 block">Bipartite degree & clustering coefficients</span>
            </div>

            <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
              <span className="text-xs text-gray-500 uppercase font-semibold">Image Cosine Similarity</span>
              <div className="text-2xl font-bold font-mono text-gray-900 mt-2">
                {shapData?.modality_breakdown?.image ? `${shapData.modality_breakdown.image.toFixed(1)}%` : '—'}
              </div>
              <span className="text-xs text-gray-500 mt-1 block">ResNet duplicate image features</span>
            </div>
          </div>

          <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm">
            <h3 className="text-sm font-bold text-gray-900 mb-1">Top Feature Importances (TreeSHAP)</h3>
            <p className="text-xs text-gray-500 mb-4">Mean absolute SHAP value impact across all 28 feature dimensions (%).</p>
            {loadingShap ? (
              <p className="text-xs text-gray-500 py-8 text-center">Loading feature importances...</p>
            ) : (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={topShapChartData}
                    layout="vertical"
                    margin={{ top: 10, right: 20, left: 100, bottom: 10 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 11, fill: '#4b5563' }} />
                    <YAxis dataKey="feature" type="category" tick={{ fontSize: 11, fill: '#4b5563' }} width={110} />
                    <Tooltip
                      formatter={(val: any) => [`${val}%`, 'Relative Importance']}
                      contentStyle={{ backgroundColor: '#fff', border: '1px solid #e5e7eb', borderRadius: '6px', fontSize: '12px' }}
                    />
                    <Bar dataKey="importance" fill="#2563eb" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm space-y-3">
            <h3 className="text-sm font-bold text-gray-900">Top 10 Feature Dimensions</h3>
            <div className="border border-gray-200 rounded-lg overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead className="bg-gray-50 text-gray-600 border-b border-gray-200 font-semibold uppercase tracking-wider">
                  <tr>
                    <th className="py-2.5 px-3">Rank</th>
                    <th className="py-2.5 px-3">Feature Name</th>
                    <th className="py-2.5 px-3">Modality Category</th>
                    <th className="py-2.5 px-3 text-right">Relative SHAP Importance</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100 font-mono">
                  {(shapData?.features || []).slice(0, 10).map((f, idx) => (
                    <tr key={idx} className="hover:bg-gray-50/50">
                      <td className="py-2.5 px-3 text-gray-500 font-bold">#{idx + 1}</td>
                      <td className="py-2.5 px-3 font-sans font-medium text-gray-900">{f.feature}</td>
                      <td className="py-2.5 px-3 font-sans capitalize text-gray-600">{f.modality}</td>
                      <td className="py-2.5 px-3 text-right font-bold text-blue-600">
                        {f.percent_importance.toFixed(2)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

