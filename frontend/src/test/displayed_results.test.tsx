import { describe, it, expect, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import { ClusteringExplainabilityPage } from '../pages/ClusteringExplainability';
import { NetworkAnalysisPage } from '../pages/NetworkAnalysis';
import * as api from '../services/api';

describe('Displayed results equal the backend values', () => {
  it('shows SHAP importance as the percentage the API returns', async () => {
    render(<ClusteringExplainabilityPage />);
    fireEvent.click(screen.getByRole('button', { name: /Explainability/i }));
    expect(await screen.findByText('16.07%')).toBeInTheDocument();
    expect(screen.queryByText('1607.00%')).toBeNull();
  });

  it('shows cluster sizes from the profiles', async () => {
    render(<ClusteringExplainabilityPage />);
    expect(await screen.findByText(/2,672 products/)).toBeInTheDocument();
    expect(screen.getByText(/655 products/)).toBeInTheDocument();
  });

  it('shows the network metrics the backend computed', async () => {
    const spy = vi.spyOn(api, 'getNetworkGraph').mockResolvedValue({
      nodes: [
        {
          id: 'p1', label: 'Product 1', type: 'product', is_suspicious: false, degree: 5,
          position: { x: 0, y: 0 }, pagerank: 0.02, clustering_coef: 0.5, weighted_degree: 35, eigenvector_cent: 0.297,
        },
      ],
      edges: [],
      stats: { total_nodes: 1, total_edges: 0, reviewer_nodes: 0, product_nodes: 1, ring_reviewers: 0, target_products: 0 },
      mode: 'test',
    });
    render(<NetworkAnalysisPage />);
    expect(await screen.findByText('35')).toBeInTheDocument();
    expect(screen.getByText('0.2970')).toBeInTheDocument();
    spy.mockRestore();
  });
});
