import React from 'react';
import { createBrowserRouter, Navigate } from 'react-router-dom';
import { Layout } from './components/layout/Layout';
import { DashboardPage } from './pages/Dashboard';
import { ProductCheckerPage } from './pages/ProductChecker';
import { ModelComparisonPage } from './pages/ModelComparison';
import { NetworkAnalysisPage } from './pages/NetworkAnalysis';
import { ClusteringExplainabilityPage } from './pages/ClusteringExplainability';
import { CompareProductsPage } from './pages/CompareProducts';
import { BulkCheckPage } from './pages/BulkCheck';
import { ModelMistakesPage } from './pages/ModelMistakes';
import { ReviewerGroupsPage } from './pages/ReviewerGroups';
import { ReportsPage } from './pages/Reports';

export const routes = [
  {
    path: '/',
    element: <Layout />,
    children: [
      {
        index: true,
        element: <Navigate to="/dashboard" replace />,
      },
      {
        path: 'dashboard',
        element: <DashboardPage />,
      },
      {
        path: 'reviewer-groups',
        element: <ReviewerGroupsPage />,
      },
      {
        path: 'product-checker',
        element: <ProductCheckerPage />,
      },
      {
        path: 'compare-products',
        element: <CompareProductsPage />,
      },
      {
        path: 'bulk-check',
        element: <BulkCheckPage />,
      },
      {
        path: 'model-comparison',
        element: <ModelComparisonPage />,
      },
      {
        path: 'model-mistakes',
        element: <ModelMistakesPage />,
      },
      {
        path: 'network-analysis',
        element: <NetworkAnalysisPage />,
      },
      {
        path: 'clustering-explainability',
        element: <ClusteringExplainabilityPage />,
      },
      {
        path: 'reports',
        element: <ReportsPage />,
      },
      // Old addresses
      {
        path: 'model-analysis',
        element: <Navigate to="/model-comparison" replace />,
      },
      {
        path: 'clustering',
        element: <Navigate to="/clustering-explainability" replace />,
      },
      {
        path: 'explainability',
        element: <Navigate to="/clustering-explainability" replace />,
      },
      {
        path: 'network-explorer',
        element: <Navigate to="/network-analysis" replace />,
      },
      {
        path: 'experiments',
        element: <Navigate to="/model-comparison" replace />,
      },
      {
        path: 'settings',
        element: <Navigate to="/dashboard" replace />,
      },
      {
        path: '*',
        element: <Navigate to="/dashboard" replace />,
      },
    ],
  },
];

export const router = createBrowserRouter(routes);
