import React from 'react';
import { modelLabel } from '../utils/modelNames';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import * as api from '../services/api';
import { EffectBars } from '../components/EffectBars';
import { ModelVotes } from '../components/ModelVotes';
import { WhatIf } from '../components/WhatIf';
import { BulkCheckPage } from '../pages/BulkCheck';
import { CompareProductsPage } from '../pages/CompareProducts';
import { ReviewerGroupsPage } from '../pages/ReviewerGroups';
import { ModelMistakesPage } from '../pages/ModelMistakes';
import { FeatureEffect, PredictionResponse, ProductDetails } from '../types';

const show = (ui: React.ReactElement) =>
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>{ui}</QueryClientProvider>);

const effect = (feature: string, value: number, change: number): FeatureEffect => ({
  feature, label: `Label ${feature}`, group: 'review', value, typical_value: 1, effect: change,
});
const prediction = (p_fake: number, effects: FeatureEffect[]) =>
  ({ p_fake, p_typical: 0.2, decision: p_fake >= 0.65 ? 'FAKE' : 'REVIEW', model_name: 'm', effects }) as PredictionResponse;
const product = (product_ID: number, features = {}) =>
  ({ product_ID, displayed_rating: 4, in_training_data: false, features }) as ProductDetails;

beforeEach(() => void vi.restoreAllMocks());
afterEach(() => void vi.useRealTimers());

describe('product features', () => {
  it('explanation shows the largest effects and adds up the rest', () => {
    const effects = [effect('big', 5, 0.3), ...Array.from({ length: 9 }, (_, i) => effect(`f${i}`, 1, 0.02))];
    show(<EffectBars prediction={prediction(0.68, effects)} />);
    expect(screen.getByText('+30.0')).toBeInTheDocument();
    const rest = screen.getByText('2 other features together').closest('li')!;
    expect(within(rest).getByText('+4.0')).toBeInTheDocument();
  });

  it('what-if sends the changed feature and reset restores the real product', async () => {
    vi.spyOn(api, 'getFeatureRanges').mockResolvedValue({ share_photo: { label: 'Photos', low: 0, typical: 0.1, high: 1 } });
    const predict = vi.spyOn(api, 'predictProduct').mockImplementation(async ({ features }) =>
      prediction(features.share_photo > 0.4 ? 0.9 : 0.6, [effect('share_photo', 1, 0.1)]));
    show(<WhatIf product={product(1, { share_photo: 0.2, w_degree: 3 })} modelName="review_network_image_tabicl" />);
    fireEvent.change(await screen.findByRole('slider'), { target: { value: '0.5' } });
    expect(await screen.findByText('90.0%')).toBeInTheDocument();
    expect(predict).toHaveBeenLastCalledWith(
      expect.objectContaining({ model_name: api.DEFAULT_MODEL, features: { share_photo: 0.5, w_degree: 3 } }));
    fireEvent.click(screen.getByText('Reset'));
    await waitFor(() => expect(screen.queryByText('90.0%')).not.toBeInTheDocument());
  });

  it('votes load only when asked and show the past record of that split', async () => {
    const spy = vi.spyOn(api, 'getModelVotes').mockResolvedValue({
      product_ID: 1, fake_votes: 1, same_split_on_holdout: { fake_votes: 1, products: 20, really_fake: 5 },
      votes: [{ model_name: 'a', label: 'A', p_fake: 0.7, votes_fake: true }, { model_name: 'b', label: 'B', p_fake: 0.1, votes_fake: false }],
    });
    show(<ModelVotes productId={1} />);
    expect(spy).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText('Ask five models'));
    expect(await screen.findByText('1 of 2')).toBeInTheDocument();
    expect(screen.getByText(/5 \(\s*25%\) were really fake/)).toBeInTheDocument();
  });

  it('comparison splits the score gap between the features', async () => {
    vi.spyOn(api, 'checkProduct').mockImplementation(async (id) => ({
      product: product(id),
      prediction: id === 2168 ? prediction(0.9, [effect('x', 7, 0.7)]) : prediction(0.3, [effect('x', 2, 0.1)]),
    }));
    show(<CompareProductsPage />);
    const row = (await screen.findByText('Label x')).closest('tr')!;
    expect(within(row).getByText('+60.0')).toBeInTheDocument();
    expect(screen.getByText(/gap of \+60.0 points/)).toBeInTheDocument();
  });

  it('bulk check uploads the file and reports skipped rows', async () => {
    const spy = vi.spyOn(api, 'predictBulk').mockResolvedValue({
      model_name: 'm', skipped: [{ row: 3, columns: ['w_degree'] }],
      results: [{ rank: 1, product_ID: '77', p_fake: 0.9, risk_tier: 'HIGH_RISK', decision: 'FAKE', main_reason: 'Photos' }],
    });
    show(<BulkCheckPage />);
    const file = new File(['a,b'], 'shop.csv', { type: 'text/csv' });
    file.text = async () => 'a,b';
    fireEvent.change(screen.getByLabelText(/Upload CSV/), { target: { files: [file] } });
    expect(await screen.findByText('77')).toBeInTheDocument();
    expect(spy).toHaveBeenCalledWith('a,b');
    expect(screen.getByText(/line 3 \(w_degree\)/)).toBeInTheDocument();
  });

  it('mistakes page shows an error instead of made-up numbers when the API fails', async () => {
    vi.spyOn(api, 'getErrorSummary').mockRejectedValue(new Error('offline'));
    show(<ModelMistakesPage />);
    expect(await screen.findByRole('alert')).toHaveTextContent('offline');
  });
});

describe('model names', () => {
  it('shows readable names and leaves unknown ones alone', () => {
    expect(modelLabel('calibrated_review_network_image_xgboost')).toBe('XGBoost, calibrated (all features)');
    expect(modelLabel('review_network_catboost')).toBe('CatBoost (review + network)');
    expect(modelLabel('network_only_stacking')).toBe('Stacking (network only)');
    expect(modelLabel('tuned_lightgbm')).toBe('LightGBM, tuned (all features)');
    expect(modelLabel('something_new')).toBe('something_new');
  });
});

describe('ReviewerGroupsPage', () => {
  const group = (group_id: number, flagged: boolean, copied_text = 0) => ({
    group_id, flagged, copied_text, score: flagged ? 95 : 40, members: 2, targets: 1, brands: 1, first_review: '2016-06',
    last_review: '2016-06', median_spread_days: 3, signals: { extreme: 1 }, five_star: 1, one_star: 0, verified: 0,
    reviews: [{ reviewer: 1, product: 1, rating: 5, date: '2016-06-01' }, { reviewer: 2, product: 1, rating: 5, date: '2016-06-04' }],
  });

  it('lists suspicious groups first and shows the others on request', async () => {
    vi.spyOn(api, 'getReviewerGroups').mockResolvedValue({
      source: 'Test', reviews: 1000, reviewers: 900, products: 50, flag_score: 70, flag_copied: 0.25, signals: { extreme: '' },
      groups: [group(1, true), group(2, false), group(3, true, 0.6)], shuffled: { runs: 10, groups: 1, flagged: 0, highest_score: 40 },
      hidden_test: [{ disguise: 0, hidden_groups: 120, found: 1, flagged: 0.9 }], behaviour: [],
    });
    show(<ReviewerGroupsPage />);
    expect(await screen.findByRole('region', { name: 'Group 1' })).toHaveTextContent('2016-06-04');
    expect(screen.queryByRole('button', { name: /Group 2/ })).toBeNull();
    fireEvent.click(screen.getByText('Show all 3 groups'));
    fireEvent.click(screen.getByRole('button', { name: /Group 2/ }));
    expect(screen.getByRole('region', { name: 'Group 2' })).toHaveTextContent('Not flagged');
    fireEvent.click(screen.getByRole('button', { name: /Group 3/ }));
    expect(screen.getByRole('region', { name: 'Group 3' })).toHaveTextContent('60% of their reviews use exactly the same words');
  });
});
