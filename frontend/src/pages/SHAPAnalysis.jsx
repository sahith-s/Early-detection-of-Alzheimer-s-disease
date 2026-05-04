import React, { useState } from 'react';
import { explainAPI } from '../api/client';
import { useApp } from '../context/AppContext';
import ChartImage from '../components/ChartImage';

export default function SHAPAnalysis() {
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState('');
  const [result,  setResult]  = useState(null);
  const { setPipelineStep } = useApp();

  const run = async () => {
    setLoading(true); setError('');
    try {
      const { data } = await explainAPI.shap();
      setResult(data);
      setPipelineStep(s => Math.max(s, 4));
    } catch(e) { setError(e.response?.data?.error || 'SHAP analysis failed'); }
    finally { setLoading(false); }
  };

  return (
    <div className="fade-in">
      <h2 className="page-title">SHAP Explainability</h2>
      <p className="page-sub">SHapley Additive exPlanations — quantify each feature's contribution to predictions using game-theoretic Shapley values.</p>

      <div className="info-box">
        <i className="fas fa-info-circle" />
        <p>
          <b>TreeExplainer</b> is used for Random Forest and XGBoost (fast, exact). <br/>
          <b>KernelExplainer</b> is used for the full voting ensemble (model-agnostic, slower).
          Analysing class: <b>{result ? result.best_class : '—'}</b>
        </p>
      </div>

      {error && <div className="alert alert-error"><i className="fas fa-exclamation-circle" /> {error}</div>}

      {!result && (
        <button className="btn btn-primary btn-lg" onClick={run} disabled={loading}>
          {loading
            ? <><span className="spinner" style={{width:18,height:18,borderWidth:2}} /> Computing SHAP values…</>
            : <><i className="fas fa-chart-bar" /> Run SHAP Analysis</>}
        </button>
      )}

      {loading && (
        <div className="loading-overlay">
          <div className="spinner" />
          <p>Computing TreeExplainer + KernelExplainer SHAP values… This can take 3–5 minutes.</p>
        </div>
      )}

      {result && (
        <div>
          <div className="alert alert-info">
            <i className="fas fa-brain" /> Analysing class: <strong>{result.best_class}</strong> (highest CV-accuracy class)
          </div>

          {result.images.map(img => (
            <ChartImage key={img.title} b64={img.img} title={img.title} icon="fa-chart-bar" />
          ))}

          <div className="section-sub"><i className="fas fa-weight-hanging" /> Model Weights in Best Ensemble</div>
          <div className="table-wrap">
            <table className="data-table">
              <thead><tr><th>Model</th><th>Test Accuracy %</th><th>Weight</th></tr></thead>
              <tbody>
                {result.model_weights.map(w => (
                  <tr key={w.model}>
                    <td>{w.model}</td>
                    <td>{w.accuracy}</td>
                    <td><span className="badge badge-cyan mono">{w.weight}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
