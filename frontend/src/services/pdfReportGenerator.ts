import jsPDF from 'jspdf';
import autoTable, { UserOptions } from 'jspdf-autotable';
import {
  PredictionResponse,
  ModelMetricRecord,
  DashboardOverview,
  ClusteringDetailsResponse,
  GlobalShapResponse,
} from '../types';
import { formatNumber } from '../utils/format';
import { SCORE_COLUMNS, algorithmName, isFinalTest } from '../utils/metrics';

type Color = [number, number, number];
const BLUE: Color = [37, 99, 235];
const DARK: Color = [15, 23, 42];
const SLATE: Color = [51, 65, 85];
const GRAY: Color = [100, 116, 139];
const LINE: Color = [226, 232, 240];
const WHITE: Color = [255, 255, 255];
const MARGIN = 14;

const DISCLAIMER =
  'Disclaimer: Predictions and risk scores are model-based estimates and should not be treated as proof of fraudulent activity.';
const PROJECT_TITLE = 'Fake Review Detection Using Machine Learning and Network Analysis';
const DEPARTMENT = 'Department of Computer Science & Engineering';

/** An A4 report that tracks the current vertical position. */
class Report {
  readonly doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  private readonly width = this.doc.internal.pageSize.getWidth();
  private readonly height = this.doc.internal.pageSize.getHeight();
  y = 44;

  constructor(title: string, projectLine: string, generatedSuffix = '') {
    this.text(title, 18, 16, BLUE, 'bold');
    this.text(PROJECT_TITLE, 25, 10, [30, 41, 59], 'bold');
    this.text(`${DEPARTMENT} • ${projectLine}`, 30, 8.5, GRAY);
    this.text(`Generated: ${new Date().toLocaleString()}${generatedSuffix}`, 34, 8.5, GRAY);
    this.rule(37);
  }

  private text(content: string | string[], y: number, size: number, color: Color, style = 'normal', x = MARGIN) {
    this.doc.setFontSize(size);
    this.doc.setFont('helvetica', style);
    this.doc.setTextColor(...color);
    this.doc.text(content, x, y);
  }

  private rule(y: number) {
    this.doc.setDrawColor(...LINE);
    this.doc.setLineWidth(0.4);
    this.doc.line(MARGIN, y, this.width - MARGIN, y);
  }

  heading(content: string, gapAfter: number) {
    this.text(content, this.y, 11, DARK, 'bold');
    this.y += gapAfter;
  }

  paragraph(content: string, gapAfter = 6) {
    this.doc.setFontSize(8.5);
    this.doc.setFont('helvetica', 'normal');
    const lines: string[] = this.doc.splitTextToSize(content, this.width - 2 * MARGIN);
    this.text(lines, this.y, 8.5, SLATE);
    this.y += lines.length * 4.2 + gapAfter;
  }

  table(options: UserOptions, fontSize = 7.5) {
    autoTable(this.doc, {
      startY: this.y,
      theme: 'striped',
      headStyles: { fillColor: BLUE, textColor: WHITE, fontStyle: 'bold' },
      styles: { fontSize, cellPadding: 2, font: 'helvetica' },
      margin: { left: MARGIN, right: MARGIN },
      ...options,
    });
    this.y = (this.doc as any).lastAutoTable.finalY + 8;
  }

  /** Add the disclaimer and page number to every page, then download the file. */
  save(filename: string) {
    const pages = this.doc.getNumberOfPages();
    for (let page = 1; page <= pages; page++) {
      this.doc.setPage(page);
      this.rule(this.height - 12);
      this.text(DISCLAIMER, this.height - 7, 7, GRAY);
      this.text(`Page ${page} of ${pages}`, this.height - 7, 7, GRAY, 'normal', this.width - 25);
    }
    this.doc.save(`${filename}_${Date.now()}.pdf`);
  }
}

export function generateProductPredictionPdf(prediction: PredictionResponse): void {
  const report = new Report('PRODUCT PREDICTION REPORT', 'Major Project');
  const verdictText = { FAKE: 'LIKELY FAKE', GENUINE: 'LIKELY GENUINE', REVIEW: 'NEEDS HUMAN REVIEW' }[prediction.decision];
  const riskTableData = [
    ['Product ID', `#${prediction.product_ID || 'Not specified'}`],
    ['Evaluated Model', prediction.model_name],
    ['Model Version', prediction.model_version || '2.1.0'],
    ['Classification Verdict', verdictText],
    ['Fake Probability', `${(prediction.p_fake * 100).toFixed(2)}% (${prediction.probability_type})`],
    ['Continuous Fraud Risk Score', `${prediction.risk_score} / 100`],
    ['Assigned Risk Tier', prediction.risk_tier.replace('_', ' ')],
    ['Trust-Adjusted Rating', `${prediction.trust_adjusted_rating.toFixed(2)} Stars`],
    ['Calibration Method', prediction.calibration_method || 'None'],
  ];

  report.heading('1. Prediction Verdict & Risk Assessment', 3);
  report.table(
    { head: [['Parameter', 'Evaluated Value']], body: riskTableData, columnStyles: { 0: { fontStyle: 'bold', cellWidth: 55 } } },
    8.5
  );

  report.heading('2. Why This Score', 5);
  report.paragraph(prediction.explanation_english || 'No explanation available.');

  report.heading('3. Notes', 5);
  report.paragraph(
    'The model uses up to three kinds of features: review behaviour, the shared-reviewer network and image similarity. The table above says whether this probability is calibrated.'
  );
  report.save(`Product_Report_${prediction.product_ID || 'sample'}`);
}

export function generateModelComparisonPdf(metrics: ModelMetricRecord[]): void {
  const report = new Report('MODEL COMPARISON & BENCHMARK REPORT', 'Major Project', ` • Evaluated Records: ${metrics.length}`);

  // Chosen by development CV; ranking on the holdout score would bias it upwards.
  const bestHoldout = metrics
    .filter((m) => typeof m.cv_fake_f1 === 'number')
    .sort((a, b) => b.cv_fake_f1! - a.cv_fake_f1!)[0];

  if (bestHoldout) {
    report.heading(
      `Best by Cross-Validation: ${bestHoldout.model} (Holdout Fake F1 ${formatNumber(bestHoldout.fake_f1)}, ROC-AUC ${formatNumber(bestHoldout.roc_auc)})`,
      6
    );
  }

  report.table({
    head: [['Algorithm', 'Modality', 'Evaluation Protocol', ...SCORE_COLUMNS.map(([label]) => label)]],
    body: metrics.map((m) => [
      algorithmName(m),
      m.feature_group || 'Not recorded',
      isFinalTest(m) ? 'Final Holdout (80/20)' : 'Historical (Random)',
      ...SCORE_COLUMNS.map(([, key]) => formatNumber(m[key])),
    ]),
    margin: { left: MARGIN, right: MARGIN, bottom: 18 },
    columnStyles: {
      0: { fontStyle: 'bold', cellWidth: 32 },
      1: { cellWidth: 26 },
      2: { cellWidth: 32 },
      3: { halign: 'right' },
      4: { halign: 'right' },
      5: { halign: 'right' },
      6: { halign: 'right', fontStyle: 'bold', textColor: BLUE },
      7: { halign: 'right', fontStyle: 'bold' },
    },
  });
  report.save('Model_Comparison_Report');
}

export function generateProjectSummaryPdf(
  overview: DashboardOverview | null,
  clustering: ClusteringDetailsResponse | null,
  shapData: GlobalShapResponse | null
): void {
  const report = new Report('PROJECT SUMMARY & EVALUATION REPORT', 'Final Year Major Project 2026');

  report.heading('1. Project Overview & Objective', 5);
  report.paragraph(
    'This project detects products whose sellers buy fake reviews. It combines how products are linked by shared reviewers with review behaviour and image similarity, and explains each score.'
  );

  const ds = overview?.dataset_statistics;
  const dsTable = [
    ['Total Catalog Products', ds ? ds.total_products.toLocaleString() : 'n/a'],
    ['Fake-Labelled Products', ds ? `${ds.fake_products_count.toLocaleString()} (${ds.fake_prevalence_pct.toFixed(1)}%)` : 'n/a'],
    ['Genuine Products', ds ? `${ds.genuine_products_count.toLocaleString()} (${(100 - ds.fake_prevalence_pct).toFixed(1)}%)` : 'n/a'],
    ['Review Dynamics Modality', '12 Features (rating velocity, extreme star ratios, length, TF-IDF)'],
    ['Network Centrality Modality', '4 Features (PageRank, weighted degree, clustering coefficient, eigenvector)'],
    ['Image Similarity Modality', '12 Features (ResNet cosine similarity distributions across reviews/products)'],
    ['Evaluation Split Protocol', '80% development / 20% holdout split, stratified by label; models chosen on development data'],
  ];

  report.heading('2. Dataset and Features', 5);
  report.table({ head: [['Attribute / Modality', 'Specification']], body: dsTable, columnStyles: { 0: { fontStyle: 'bold', cellWidth: 60 } } });

  const progRows = (overview?.feature_group_progression || []).map((p) => [
    p.group,
    `${p.features} features`,
    `${(p.f1 * 100).toFixed(2)}%`,
    `${(p.auc * 100).toFixed(2)}%`,
    p.protocol || 'Final Independent Test',
  ]);

  report.heading('3. Main Results', 5);
  if (progRows.length > 0) {
    report.table({
      head: [['Feature Modality Group', 'Dimensions', 'Holdout Fake F1', 'Holdout ROC-AUC', 'Evaluation Protocol']],
      body: progRows,
      columnStyles: { 2: { fontStyle: 'bold', textColor: BLUE }, 3: { fontStyle: 'bold' } },
    });
  }

  const pct = (value?: number) => (value === undefined ? 'n/a' : `${(value * 100).toFixed(2)}%`);
  const [cluster0, cluster1] = clustering?.k2_profiles ?? [];
  const clustText = `• K-Means separation peaks at k=${clustering?.optimal_k ?? 'n/a'} with silhouette score ${clustering?.optimal_silhouette?.toFixed(4) ?? 'n/a'}. At k=2, fake-buyer prevalence is ${pct(cluster1?.ground_truth_fake_prevalence)} in Cluster 1 and ${pct(cluster0?.ground_truth_fake_prevalence)} in Cluster 0.\n• TreeSHAP attributes ${shapData?.modality_breakdown?.network?.toFixed(1) ?? 'n/a'}% of total importance to network centrality.`;
  report.heading('4. Clustering and Feature Importance', 5);
  report.paragraph(clustText);
  report.save('Project_Summary_Report');
}
