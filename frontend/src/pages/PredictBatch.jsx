import React, { useState } from 'react';
import { predictAPI } from '../api/client';
import ChartImage from '../components/ChartImage';

export default function PredictBatch() {
  const [file,    setFile]    = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState('');
  const [result,  setResult]  = useState(null);
  const [drag,    setDrag]    = useState(false);

  const handleFile = f => { if (f?.name.endsWith('.csv')) setFile(f); };

  const submit = async () => {
    if (!file) return;
    setLoading(true); setError('');
    try {
      const { data } = await predictAPI.batch(file);
      setResult(data);
    } catch(e) {
      setError(e.response?.data?.error || 'Prediction failed');
    } finally { setLoading(false); }
  };

  return (
    <div className="fade-in">
      <h2 className="page-title">Batch Prediction + LIME Analysis</h2>
      <p className="page-sub">
        Upload a CSV of new patient records to get Alzheimer's risk predictions with per-model votes.
        <strong> LIME explanations are automatically generated and shown here</strong> for every
        Alzheimer-flagged patient — no separate LIME tab needed.
      </p>

      {error && (
        <div className="alert alert-error">
          <i className="fas fa-exclamation-circle" /> {error}
        </div>
      )}

      {/* ── File Upload ── */}
      <div className="card" style={{ maxWidth: 560, marginBottom: '1.5rem' }}>
        <div
          className={`upload-zone ${drag ? 'drag' : ''}`}
          onDragOver={e => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={e => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files[0]); }}
        >
          <i className="fas fa-file-medical" />
          <h4>{file ? file.name : 'Drop patient CSV here'}</h4>
          <p>Must include same feature columns as training dataset</p>
          <input type="file" accept=".csv" onChange={e => handleFile(e.target.files[0])} />
        </div>
        {file && (
          <div className="file-selected">
            <i className="fas fa-check" /> {file.name}
          </div>
        )}
        <button
          className="btn btn-primary"
          style={{ marginTop: '1rem', width: '100%' }}
          onClick={submit}
          disabled={!file || loading}
        >
          {loading
            ? <><span className="spinner" style={{ width: 16, height: 16, borderWidth: 2 }} /> Predicting &amp; Generating LIME…</>
            : <><i className="fas fa-search" /> Run Batch Prediction + LIME</>}
        </button>
      </div>

      {result && (
        <div className="fade-in">
          {/* ── Summary Metrics ── */}
          <div className="metrics-row">
            <div className="metric-card cyan">
              <div className="metric-val">{result.total}</div>
              <div className="metric-label">Total Patients</div>
            </div>
            <div className="metric-card green">
              <div className="metric-val">{result.normal}</div>
              <div className="metric-label">No Alzheimer</div>
            </div>
            <div className="metric-card red">
              <div className="metric-val">{result.alzheimer}</div>
              <div className="metric-label">Alzheimer Detected</div>
            </div>
          </div>

          <ChartImage b64={result.pie_chart} title="Prediction Distribution" icon="fa-chart-pie" />

          {/* ── LIME Explanations for Alzheimer Patients ── */}
          {result.lime_results && result.lime_results.length > 0 && (
            <div style={{ marginTop: '2rem' }}>
              <div className="section-sub">
                <i className="fas fa-microscope" /> LIME Explanations — Alzheimer-Flagged Patients
              </div>
              <div className="info-box">
                <i className="fas fa-info-circle" />
                <p>
                  LIME explains <strong>each individual Alzheimer-flagged patient</strong> by perturbing 
                  their specific clinical features and fitting a local surrogate model. 
                  Features shown in <strong>original clinical names</strong>.&nbsp;
                  <span style={{ color: 'var(--red)' }}>■ Red</span> = pushes toward Alzheimer &nbsp;
                  <span style={{ color: 'var(--green)' }}>■ Green</span> = pushes toward Normal.
                </p>
              </div>
              {result.lime_results.map((lr, i) => (
                <div key={i} className="card" style={{ marginBottom: '1.5rem' }}>
                  <div className="card-title" style={{ color: 'var(--red)' }}>
                    <i className="fas fa-user-injured" /> Patient {lr.patient_id} — Alzheimer Detected
                  </div>
                  <img
                    src={`data:image/png;base64,${lr.img}`}
                    alt={`LIME for ${lr.patient_id}`}
                    className="shap-img"
                    style={{ maxWidth: 680 }}
                  />
                  <div className="table-wrap" style={{ marginTop: '1rem' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Rank</th>
                          <th>Clinical Feature</th>
                          <th>LIME Coefficient</th>
                          <th>Direction</th>
                        </tr>
                      </thead>
                      <tbody>
                        {lr.explanations.map((e, j) => (
                          <tr key={j}>
                            <td className="mono">{j + 1}</td>
                            <td className="mono">{e.feature}</td>
                            <td className="mono">{e.coefficient.toFixed(5)}</td>
                            <td style={{
                              color: e.coefficient > 0 ? 'var(--red)' : 'var(--green)',
                              fontWeight: 600
                            }}>
                              {e.coefficient > 0 ? '🔴 Toward Alzheimer' : '🟢 Toward Normal'}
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

          {/* ── Full Predictions Table ── */}
          <div className="section-sub" style={{ marginTop: '2rem' }}>
            <i className="fas fa-table" /> All Predictions with Model Votes
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Patient ID</th>
                  {result.predictions[0] &&
                    Object.keys(result.predictions[0].votes).map(m => (
                      <th key={m}>{m.split(' ')[0]}</th>
                    ))}
                  <th>Ensemble Result</th>
                </tr>
              </thead>
              <tbody>
                {result.predictions.map(p => (
                  <tr key={p.index}>
                    <td className="mono">{p.index}</td>
                    <td className="mono">{p.patient_id}</td>
                    {Object.values(p.votes).map((v, i) => (
                      <td key={i} style={{
                        color: v.includes('Alzheimer D') ? 'var(--red)' : 'var(--green)',
                        fontSize: '.78rem', fontWeight: 600
                      }}>
                        {v.includes('Alzheimer D') ? '⚠' : '✓'}
                      </td>
                    ))}
                    <td style={{
                      color: p.result_class === 1 ? 'var(--red)' : 'var(--green)',
                      fontWeight: 700
                    }}>
                      {p.result_class === 1 ? '⚠️' : '✅'} {p.result}
                    </td>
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
