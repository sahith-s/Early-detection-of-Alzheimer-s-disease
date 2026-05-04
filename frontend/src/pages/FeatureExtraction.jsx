import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { featuresAPI } from '../api/client';
import { useApp } from '../context/AppContext';
import ChartImage from '../components/ChartImage';

export default function FeatureExtraction() {
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState('');
  const [result,  setResult]  = useState(null);
  const { setPipelineStep } = useApp();
  const nav = useNavigate();

  const run = async () => {
    setLoading(true); setError('');
    try {
      const { data } = await featuresAPI.extract();
      setResult(data);
      setPipelineStep(s => Math.max(s, 2));
    } catch(e) { setError(e.response?.data?.error || 'Feature extraction failed'); }
    finally { setLoading(false); }
  };

  return (
    <div className="fade-in">
      <h2 className="page-title">NCA-F Feature Extraction</h2>
      <p className="page-sub">Two-stage supervised dimensionality reduction: Neighbourhood Component Analysis + Correlation Filtration.</p>

      <div className="info-box">
        <i className="fas fa-info-circle" />
        <p>
          <b>Stage 1 — NCA:</b> Supervised transform that maximises KNN classification accuracy. Uses Alzheimer class labels. <br/>
          <b>Stage 2 — Correlation Filter:</b> Removes NCA components with |Pearson r| &gt; 0.90, eliminating redundancy.
        </p>
      </div>

      {error && <div className="alert alert-error"><i className="fas fa-exclamation-circle" /> {error}</div>}

      {!result && (
        <button className="btn btn-primary btn-lg" onClick={run} disabled={loading}>
          {loading
            ? <><span className="spinner" style={{width:18,height:18,borderWidth:2}} /> Running NCA-F…</>
            : <><i className="fas fa-play" /> Run NCA-F Feature Extraction</>}
        </button>
      )}

      {loading && (
        <div className="loading-overlay">
          <div className="spinner" />
          <p>Computing Neighbourhood Component Analysis… This may take 30–60 seconds.</p>
        </div>
      )}

      {result && (
        <div>
          <div className="metrics-row">
            <div className="metric-card cyan"><div className="metric-val">{result.total_records}</div><div className="metric-label">Total Records</div></div>
            <div className="metric-card orange"><div className="metric-val">{result.raw_features}</div><div className="metric-label">Original Features</div></div>
            <div className="metric-card purple"><div className="metric-val">{result.nca_components}</div><div className="metric-label">After NCA</div></div>
            <div className="metric-card green"><div className="metric-val">{result.final_features}</div><div className="metric-label">After Corr. Filter</div></div>
            <div className="metric-card cyan"><div className="metric-val">{result.train_samples}</div><div className="metric-label">Train Samples (80%)</div></div>
            <div className="metric-card purple"><div className="metric-val">{result.test_samples}</div><div className="metric-label">Test Samples (20%)</div></div>
          </div>

          <div className="section-sub"><i className="fas fa-list" /> Selected NCA-F Feature Names</div>
          <div style={{display:'flex',flexWrap:'wrap',gap:'.4rem',marginBottom:'1.5rem'}}>
            {(result.nca_display_names || result.feature_names || []).map(f => (
              <span key={f} className="badge badge-cyan mono">{f}</span>
            ))}
          </div>

          <ChartImage b64={result.variance_chart} title="NCA-F: Per-component and Cumulative Variance" />

          <div className="alert alert-success" style={{marginTop:'1rem'}}>
            <i className="fas fa-check-circle" /> Reduced from <strong>{result.raw_features}</strong> to <strong>{result.final_features}</strong> features.
            Proceed to <strong>Run ML</strong>.
          </div>
          <button className="btn btn-primary" onClick={()=>nav('/dashboard/runml')}>
            Next: Train Models <i className="fas fa-arrow-right" />
          </button>
        </div>
      )}
    </div>
  );
}
