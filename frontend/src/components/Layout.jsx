import React from 'react';
import { useLocation } from 'react-router-dom';
import Sidebar from './Sidebar';

const TITLES = {
  '/dashboard/dataset':  'Load Dataset',
  '/dashboard/features': 'NCA-F Feature Extraction',
  '/dashboard/runml':    'Run ML & Parameter Tuning',
  '/dashboard/shap':     'SHAP Explainability',
  '/dashboard/lime':     'LIME Explainability',
  '/dashboard/predict':  'Batch Prediction',
  '/dashboard/single':   'Single Patient Prediction',
  '/dashboard':          'Dashboard',
};

export default function Layout({ children }) {
  const loc = useLocation();
  const title = TITLES[loc.pathname] || 'AlzheimerAI';
  const parts = title.split(' ');

  return (
    <div className="dashboard">
      <Sidebar />
      <main className="main-content">
        <header className="top-bar">
          <div className="breadcrumb">
            <i className="fas fa-home" />
            <span>Dashboard</span>
            <i className="fas fa-chevron-right sep" />
            <span>{title}</span>
          </div>
          <div className="status-label">
            <div className="status-dot" />
            System Online
          </div>
        </header>
        <div className="content-area">
          {children}
        </div>
      </main>
    </div>
  );
}
