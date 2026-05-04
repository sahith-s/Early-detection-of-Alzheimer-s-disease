import React, { useState } from 'react';
import { explainAPI } from '../api/client';
import { useApp } from '../context/AppContext';
import ChartImage from '../components/ChartImage';

export default function LIMEAnalysis() {
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState('');
  const [result,  setResult]  = useState(null);
  const { setPipelineStep } = useApp();

  const run = async () => {
    setLoading(true); setError('');
    try {
      const { data } = await explainAPI.lime();
      setResult(data);
      setPipelineStep(s => Math.max(s, 5));
    } catch(e) { setError(e.response?.data?.error || 'LIME analysis failed'); }
    finally { setLoading(false); }
  };

  return (
    <div className="fade-in">
      <h2 className="page-title">LIME Explainability</h2>
      <p className="page-sub">Local Interpretable Model-agnostic Explanations — perturbation-based local surrogate model for each individual prediction.</p>

      <div className="info-box">
        <i className="fas fa-info-circle" />
        <p>
          LIME generates <b>500 synthetic neighbours</b> around each patient's data point, gets ensemble predictions,
          fits a weighted Ridge regression, and uses the coefficients as feature importances. <br/>
          <span style={{color:'var(--red)'}}>■</span> <b>Red bars</b> push toward Alzheimer.&nbsp;
          <span style={{color:'var(--green)'}}>■</span> <b>Green bars</b> push toward Normal.
        </p>
      </div>

      {error && <div className="alert alert-error"><i className="fas fa-exclamation-circle" /> {error}</div>}

      {!result && (
        <button className="btn btn-primary btn-lg" onClick={run} disabled={loading}>
          {loading
            ? <><span className="spinner" style={{width:18,height:18,borderWidth:2}} /> Running LIME…</>
            : <><i className="fas fa-microscope" /> Run LIME Analysis</>}
        </button>
      )}

      {loading && (
        <div className="loading-overlay">
          <div className="spinner" />
          <p>Computing perturbation-based LIME explanations for 5 test patients + global summary…</p>
        </div>
      )}

      {result && (
        <div>
          <ChartImage b64={result.global_img} title="LIME – Global Feature Importance (mean over test set)" icon="fa-globe" />

          {result.patients.map(p => (
            <div key={p.patient_num} className="card" style={{marginTop:'1.5rem'}}>
              <div className="card-header">
                <div className="card-title">
                  <i className="fas fa-user" /> Patient {p.patient_num}
                  <span className="badge badge-cyan" style={{marginLeft:'.5rem'}}>True: {p.true_label}</span>
                  <span className={`badge ${p.pred_label === p.true_label ? 'badge-green' : 'badge-red'}`} style={{marginLeft:'.3rem'}}>
                    Pred: {p.pred_label}
                  </span>
                </div>
              </div>
              <img src={`data:image/png;base64,${p.img}`} alt={`Patient ${p.patient_num}`} className="shap-img" />
              <div className="table-wrap" style={{marginTop:'.75rem'}}>
                <table className="data-table">
                  <thead><tr><th>Rank</th><th>Feature</th><th>Coefficient</th><th>Direction</th></tr></thead>
                  <tbody>
                    {p.explanations.map((e,i) => (
                      <tr key={i}>
                        <td className="mono">{i+1}</td>
                        <td className="mono">{e.feature}</td>
                        <td className="mono">{e.coefficient.toFixed(5)}</td>
                        <td style={{color: e.coefficient>0 ? 'var(--red)' : 'var(--green)', fontWeight:600}}>
                          {e.coefficient>0 ? '🔴 Toward Alzheimer' : '🟢 Toward Normal'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
