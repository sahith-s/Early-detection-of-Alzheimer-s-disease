import React, { useState, useEffect } from 'react';
import { predictAPI } from '../api/client';

export default function PredictSingle() {
  const [formFeatures,  setFormFeatures]  = useState([]); // NCA-selected features (for the form)
  const [allFeatures,   setAllFeatures]   = useState([]); // all original features (for payload)
  const [patientId,     setPatientId]     = useState('Patient-001');
  const [values,        setValues]        = useState({});
  const [loading,       setLoading]       = useState(false);
  const [error,         setError]         = useState('');
  const [result,        setResult]        = useState(null);

  useEffect(() => {
    predictAPI.getFeatures()
      .then(({ data }) => {
        // form shows only NCA-selected original features
        const form = data.feature_names || [];
        const all  = data.all_feature_names || form;
        setFormFeatures(form);
        setAllFeatures(all);
        const init = {};
        all.forEach(f => { init[f] = 0; });
        setValues(init);
      })
      .catch(() => {});
  }, []);

  const submit = async (e) => {
    e.preventDefault();
    setLoading(true); setError(''); setResult(null);
    try {
      const payload = { patient_id: patientId, ...values };
      const { data } = await predictAPI.single(payload);
      setResult(data);
    } catch(err) {
      setError(err.response?.data?.error || 'Prediction failed');
    } finally { setLoading(false); }
  };

  const isAlzheimer = result?.result_class === 1;

  return (
    <div className="fade-in">
      <h2 className="page-title">Single Patient Prediction</h2>
      <p className="page-sub">
        Enter values for the <strong>NCA-F selected clinical features</strong>. 
        All 7 ensemble models vote and a LIME explanation is generated instantly 
        to explain <em>why</em> this specific patient was classified as it was.
      </p>

      {error && (
        <div className="alert alert-error">
          <i className="fas fa-exclamation-circle" /> {error}
        </div>
      )}

      {/* ── Result Banner ── */}
      {result && (
        <div className={`result-card ${isAlzheimer ? 'alzheimer' : 'normal'} fade-in`}>
          <div className="result-icon">{isAlzheimer ? '⚠️' : '✅'}</div>
          <div>
            <div className="result-label">{result.result}</div>
            <div className="result-meta">
              Patient: <strong>{result.patient_id}</strong>
              {result.confidence && (
                <>&nbsp;|&nbsp; Confidence: <strong>{result.confidence}%</strong></>
              )}
              &nbsp;|&nbsp;
              <strong>{result.vote_count?.[1] ?? 0}</strong> / {Object.keys(result.votes || {}).length} models voted Alzheimer
            </div>
          </div>
        </div>
      )}

      {/* ── Per-model Votes ── */}
      {result && (
        <div>
          <div className="section-sub">
            <i className="fas fa-vote-yea" /> Individual Model Votes
          </div>
          <div className="vote-grid">
            {Object.entries(result.votes || {}).map(([model, v]) => (
              <div key={model} className={`vote-item ${v.class === 1 ? 'alzheimer' : 'normal'}`}>
                <div className="model-name">{model}</div>
                <div className="vote-result">
                  {v.class === 1 ? '⚠️' : '✅'} {v.label}
                </div>
              </div>
            ))}
          </div>

          {/* ── LIME Explanation ── */}
          {result.lime_img && (
            <div style={{ marginTop: '1.8rem' }}>
              <div className="section-sub">
                <i className="fas fa-microscope" /> LIME Explanation — Why was this patient classified as "{result.result}"?
              </div>
              <div className="info-box">
                <i className="fas fa-info-circle" />
                <p>
                  LIME explains <strong>this specific patient's prediction</strong> by perturbing their features 
                  and fitting a local surrogate model. Features are shown in their <strong>original clinical names</strong>.
                  &nbsp;<span style={{ color: 'var(--red)' }}>■ Red</span> = pushes toward Alzheimer &nbsp;
                  <span style={{ color: 'var(--green)' }}>■ Green</span> = pushes toward Normal.
                  Bar length = influence strength.
                </p>
              </div>
              <img
                src={`data:image/png;base64,${result.lime_img}`}
                alt="LIME explanation"
                className="shap-img"
                style={{ maxWidth: 700 }}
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
                    {result.lime_explanations.map((e, i) => (
                      <tr key={i}>
                        <td className="mono">{i + 1}</td>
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
          )}
          <hr style={{ border: 'none', borderTop: '1px solid var(--border)', margin: '2rem 0' }} />
        </div>
      )}

      {/* ── Input Form ── */}
      <form onSubmit={submit}>
        <div className="card" style={{ marginBottom: '1.2rem' }}>
          <div className="form-group" style={{ maxWidth: 320 }}>
            <label style={{ display: 'block', marginBottom: '.4rem', fontSize: '.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>
              <i className="fas fa-id-card" style={{ color: 'var(--cyan)', marginRight: '.3rem' }} /> Patient ID
            </label>
            <input
              className="form-control"
              value={patientId}
              onChange={e => setPatientId(e.target.value)}
              placeholder="e.g. P-0042"
            />
          </div>
        </div>

        {formFeatures.length > 0 ? (
          <div className="card">
            <div className="card-title" style={{ marginBottom: '.5rem' }}>
              <i className="fas fa-sliders-h" /> Patient Clinical Feature Values
            </div>
            <p style={{ fontSize: '.8rem', color: 'var(--text-muted)', marginBottom: '1rem' }}>
              Showing <strong>{formFeatures.length}</strong> NCA-F selected features 
              (from {allFeatures.length} total). Only clinically significant features retained.
            </p>
            <div className="feature-grid">
              {formFeatures.map(f => (
                <div key={f} className="feature-field">
                  <label>{f}</label>
                  <input
                    type="number"
                    step="any"
                    className="form-control"
                    value={values[f] ?? 0}
                    onChange={e => setValues({ ...values, [f]: parseFloat(e.target.value) || 0 })}
                  />
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="alert alert-info">
            <i className="fas fa-info-circle" /> Feature names not loaded.
            Complete <strong>Load Dataset → Feature Extraction → Run ML</strong> first.
          </div>
        )}

        <button
          className="btn btn-primary btn-lg"
          type="submit"
          disabled={loading || formFeatures.length === 0}
          style={{ marginTop: '1.2rem' }}
        >
          {loading
            ? <><span className="spinner" style={{ width: 18, height: 18, borderWidth: 2 }} /> Predicting &amp; Explaining…</>
            : <><i className="fas fa-stethoscope" /> Predict &amp; Get LIME Explanation</>}
        </button>
      </form>
    </div>
  );
}
