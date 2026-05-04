import React from 'react';
import { Routes, Route, Navigate, Outlet } from 'react-router-dom';
import { AppProvider, useApp } from './context/AppContext';
import Layout from './components/Layout';

import Landing          from './pages/Landing';
import Login            from './pages/Login';
import Register         from './pages/Register';
import Dashboard        from './pages/Dashboard';
import LoadDataset      from './pages/LoadDataset';
import FeatureExtraction from './pages/FeatureExtraction';
import RunML            from './pages/RunML';
import SHAPAnalysis     from './pages/SHAPAnalysis';
import PredictBatch     from './pages/PredictBatch';
import PredictSingle    from './pages/PredictSingle';

function ProtectedRoute() {
  const { user } = useApp();
  return user ? <Layout><Outlet /></Layout> : <Navigate to="/login" replace />;
}

function AppRoutes() {
  return (
    <Routes>
      <Route path="/"          element={<Landing />} />
      <Route path="/login"     element={<Login />} />
      <Route path="/register"  element={<Register />} />
      <Route element={<ProtectedRoute />}>
        <Route path="/dashboard"           element={<Dashboard />} />
        <Route path="/dashboard/dataset"   element={<LoadDataset />} />
        <Route path="/dashboard/features"  element={<FeatureExtraction />} />
        <Route path="/dashboard/runml"     element={<RunML />} />
        <Route path="/dashboard/shap"      element={<SHAPAnalysis />} />
        <Route path="/dashboard/predict"   element={<PredictBatch />} />
        <Route path="/dashboard/single"    element={<PredictSingle />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export default function App() {
  return (
    <AppProvider>
      <AppRoutes />
    </AppProvider>
  );
}
