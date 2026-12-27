import { ModelMetricRecord } from '../types';
import { formatNumber } from './format';
import { algorithmLabel } from './modelNames';

export const algorithmName = (m: ModelMetricRecord): string => algorithmLabel(m.model.replace('legacy_', ''));

export const protocolName = (m: ModelMetricRecord): string => m.evaluation_type || m.evaluation_protocol || 'Not recorded';

export const isFinalTest = (m: ModelMetricRecord): boolean => protocolName(m).toLowerCase().includes('final');

/** Final test results first, then historical ones, each from best to worst F1. */
export const byResult = (a: ModelMetricRecord, b: ModelMetricRecord): number =>
  Number(isFinalTest(b)) - Number(isFinalTest(a)) || (b.fake_f1 ?? 0) - (a.fake_f1 ?? 0);

/** The scores every results table shows, in order. */
export const SCORE_COLUMNS = [
  ['Accuracy', 'accuracy'],
  ['Precision', 'fake_precision'],
  ['Recall', 'fake_recall'],
  ['Fake F1', 'fake_f1'],
  ['ROC-AUC', 'roc_auc'],
  ['PR-AUC', 'pr_auc'],
  ['MCC', 'mcc'],
  ['Brier', 'brier_score'],
] as const;

export function downloadFile(content: string, type: string, filename: string): void {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export const today = (): string => new Date().toISOString().split('T')[0];

export function downloadMetricsCsv(metrics: ModelMetricRecord[]): void {
  const header = ['Algorithm', 'Feature Group', 'Evaluation Protocol', ...SCORE_COLUMNS.map(([label]) => label), 'Experiment ID'];
  const rows = metrics.map((m) => [
    `"${m.model}"`,
    `"${m.feature_group || 'Not recorded'}"`,
    `"${protocolName(m)}"`,
    ...SCORE_COLUMNS.map(([, key]) => formatNumber(m[key], 4, 'Not recorded')),
    `"${m.experiment_id || 'Not recorded'}"`,
  ]);
  const csv = [header, ...rows].map((row) => row.join(',')).join('\n');
  downloadFile(csv, 'text/csv;charset=utf-8;', `model_comparison_${today()}.csv`);
}
