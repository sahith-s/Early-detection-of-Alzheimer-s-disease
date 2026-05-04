import React, { useState, useEffect, useRef, useCallback } from 'react';
import { mlAPI } from '../api/client';
import { useApp } from '../context/AppContext';
import ChartImage from '../components/ChartImage';

// ── Colour helpers ────────────────────────────────────────────────────────────
const LEVEL_COLOR = {
  info:    'var(--text-muted)',
  success: 'var(--green)',
  warning: 'var(--orange)',
  error:   'var(--red)',
  step:    'var(--cyan)',
};
const LEVEL_ICON = {
  info:    'fa-circle-dot',
  success: 'fa-check-circle',
  warning: 'fa-exclamation-triangle',
  error:   'fa-times-circle',
  step:    'fa-chevron-right',
};

// ── Small reusable atoms ──────────────────────────────────────────────────────
function Badge({ children, color = 'var(--cyan)', bg = 'var(--cyan-dim)', icon }) {
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 5,
      background: bg, color, border: `1px solid ${color}`,
      borderRadius: 20, padding: '3px 12px', fontSize: '.76rem', fontWeight: 600,
    }}>
      {icon && <i className={`fas ${icon}`} style={{ fontSize: '.7rem' }} />}
      {children}
    </span>
  );
}

function StatePill({ status }) {
  const map = {
    idle:     { label: 'No Model',      color: 'var(--text-muted)', bg: 'var(--bg3)',      icon: 'fa-circle' },
    training: { label: 'Training…',     color: 'var(--orange)',     bg: 'rgba(255,169,77,.12)', icon: 'fa-spinner fa-spin' },
    complete: { label: 'Model Ready',   color: 'var(--green)',      bg: 'rgba(81,207,102,.1)',  icon: 'fa-check-circle' },
    cached:   { label: 'Pre-trained',   color: 'var(--cyan)',       bg: 'var(--cyan-dim)',  icon: 'fa-bolt' },
    error:    { label: 'Training Error',color: 'var(--red)',        bg: 'rgba(255,107,107,.1)', icon: 'fa-times-circle' },
  };
  const cfg = map[status] || map.idle;
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 6,
      background: cfg.bg, color: cfg.color,
      border: `1px solid ${cfg.color}`,
      borderRadius: 20, padding: '4px 14px', fontSize: '.8rem', fontWeight: 600,
    }}>
      <i className={`fas ${cfg.icon}`} style={{ fontSize: '.75rem' }} />
      {cfg.label}
    </span>
  );
}

function ProgressBar({ pct, active }) {
  return (
    <div style={{
      background: 'var(--bg3)', borderRadius: 8, height: 10,
      overflow: 'hidden', border: '1px solid var(--border)',
    }}>
      <div style={{
        height: '100%', width: `${pct}%`,
        background: active
          ? 'linear-gradient(90deg, var(--cyan), #0077b6)'
          : 'var(--green)',
        borderRadius: 8,
        transition: 'width .5s ease',
        boxShadow: active ? '0 0 8px rgba(0,212,255,.5)' : 'none',
      }} />
    </div>
  );
}

function LogPanel({ logs, logRef }) {
  return (
    <div ref={logRef} style={{
      background: 'var(--bg)',
      border: '1px solid var(--border)',
      borderRadius: 10,
      maxHeight: 300,
      overflowY: 'auto',
      fontFamily: 'var(--mono)',
      fontSize: '.78rem',
      padding: '10px 14px',
      lineHeight: 1.8,
    }}>
      {logs.length === 0 && (
        <span style={{ color: 'var(--text-dim)' }}>Waiting for training to start…</span>
      )}
      {logs.map((entry, i) => (
        <div key={i} style={{ display: 'flex', gap: 10, alignItems: 'flex-start' }}>
          <span style={{ color: 'var(--text-dim)', minWidth: 60, userSelect: 'none' }}>
            {entry.time}
          </span>
          <i className={`fas ${LEVEL_ICON[entry.level] || 'fa-circle-dot'}`}
             style={{ color: LEVEL_COLOR[entry.level] || 'var(--text-muted)', marginTop: 3, fontSize: '.65rem', minWidth: 12 }} />
          <span style={{ color: LEVEL_COLOR[entry.level] || 'var(--text-muted)', whiteSpace: 'pre-wrap' }}>
            {entry.message}
          </span>
        </div>
      ))}
    </div>
  );
}

function MetricRow({ label, base, ens }) {
  const gain = (typeof base === 'number' && typeof ens === 'number')
    ? (ens - base).toFixed(2) : null;
  return (
    <tr>
      <td style={{ fontWeight: 600, textTransform: 'capitalize' }}>{label}</td>
      <td className="mono">{base}%</td>
      <td className="mono" style={{ color: 'var(--cyan)', fontWeight: 700 }}>{ens}%</td>
      <td className="mono" style={{
        color: gain && parseFloat(gain) >= 0 ? 'var(--green)' : 'var(--red)',
        fontWeight: 600,
      }}>
        {gain !== null ? `+${gain}%` : '—'}
      </td>
    </tr>
  );
}

// ── Main component ────────────────────────────────────────────────────────────
const METRIC_COLS = ['accuracy', 'precision', 'recall', 'f1', 'auc'];

export default function RunML() {
  // ── state ──────────────────────────────────────────────────────────────────
  const [checking,     setChecking]     = useState(true);
  const [modelMode,    setModelMode]    = useState('auto');      // 'auto' | 'pretrained' | 'retrain'
  const [uiStatus,     setUiStatus]     = useState('idle');      // idle | training | complete | cached | error
  const [progress,     setProgress]     = useState(0);
  const [logs,         setLogs]         = useState([]);
  const [result,       setResult]       = useState(null);
  const [error,        setError]        = useState('');
  const [showLogs,     setShowLogs]     = useState(true);
  const [activeTab,    setActiveTab]    = useState('metrics');   // metrics | classifiers | tuning
  const [modelInfo,    setModelInfo]    = useState(null);        // {exists, features, cached}
  const [pollingActive, setPollingActive] = useState(false);

  const { setPipelineStep } = useApp();
  const logRef   = useRef(null);
  const pollRef  = useRef(null);
  const trainReqRef = useRef(null);

  // ── Auto-scroll log panel ─────────────────────────────────────────────────
  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs]);

  // ── Poll /ml/logs/ while training ─────────────────────────────────────────
  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    setPollingActive(false);
  }, []);

  const startPolling = useCallback(() => {
    if (pollRef.current) return;
    setPollingActive(true);
    pollRef.current = setInterval(async () => {
      try {
        const { data } = await mlAPI.logs();
        setProgress(data.progress || 0);
        setLogs(data.logs || []);
        if (data.status === 'complete' || data.status === 'error') {
          stopPolling();
          if (data.status === 'error') {
            setUiStatus('error');
            setError('Training encountered an error. Check the log for details.');
          }
        }
      } catch (_) {}
    }, 1500);
  }, [stopPolling]);

  useEffect(() => () => stopPolling(), [stopPolling]);

  // ── On mount: check model status ──────────────────────────────────────────
  useEffect(() => {
    (async () => {
      try {
        const { data } = await mlAPI.status();
        setModelInfo(data);
        if (data.exists && data.cached) {
          setResult(data.cached);
          setUiStatus('cached');
          setProgress(100);
          setPipelineStep(s => Math.max(s, 3));
        }
      } catch (_) {}
      finally { setChecking(false); }
    })();
  }, []);

  // ── Fire training request ─────────────────────────────────────────────────
  const runTrain = async (force = false) => {
    setError('');
    setResult(null);
    setLogs([]);
    setProgress(0);
    setUiStatus('training');
    setShowLogs(true);
    startPolling();

    try {
      // Fire the long-running request (it will complete in the background)
      const { data } = force ? await mlAPI.retrain() : await mlAPI.train();
      stopPolling();

      // Final log fetch to get all 100% entries
      try {
        const { data: finalLogs } = await mlAPI.logs();
        setLogs(finalLogs.logs || []);
      } catch (_) {}

      setResult(data);
      setProgress(100);
      setUiStatus(data.from_cache ? 'cached' : 'complete');
      setPipelineStep(s => Math.max(s, 3));
    } catch (e) {
      stopPolling();
      setUiStatus('error');
      setError(e.response?.data?.error || 'Training failed. Check the log panel.');
    }
  };

  // ── Derived helpers ────────────────────────────────────────────────────────
  const isTraining  = uiStatus === 'training';
  const hasResult   = !!result;
  const isCached    = uiStatus === 'cached' || result?.from_cache;
  const canTrain    = !isTraining;

  // ─────────────────────────────────────────────────────────────────────────
  if (checking) {
    return (
      <div className="fade-in" style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '3rem' }}>
        <span className="spinner" style={{ width: 22, height: 22, borderWidth: 3 }} />
        <span style={{ color: 'var(--text-muted)' }}>Checking for saved model…</span>
      </div>
    );
  }

  // ─────────────────────────────────────────────────────────────────────────
  return (
    <div className="fade-in">

      {/* ── Page header ── */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.5rem' }}>
        <div>
          <h2 className="page-title" style={{ marginBottom: '.35rem' }}>Run ML &amp; Parameter Tuning</h2>
          <p className="page-sub" style={{ marginBottom: 0 }}>
            Train 7 classifiers &amp; test 6 voting configurations (Hard / Soft × Degree 1 / 2 / 3) via 5-Fold CV.
          </p>
        </div>
        <StatePill status={uiStatus} />
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: '1.25rem' }}>
          <i className="fas fa-exclamation-circle" /> {error}
        </div>
      )}

      {/* ═══════════════════════════════════════════════════════════════
          CONTROL CARD  — dropdown + action buttons
      ═══════════════════════════════════════════════════════════════ */}
      <div className="card" style={{ marginBottom: '1.5rem' }}>

        {/* Row 1: model selection dropdown */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap', marginBottom: '1.25rem' }}>
          <label style={{ color: 'var(--text-muted)', fontSize: '.85rem', fontWeight: 600, minWidth: 120 }}>
            <i className="fas fa-sliders-h" style={{ marginRight: 6 }} />
            Model Source
          </label>

          <select
            value={modelMode}
            onChange={e => setModelMode(e.target.value)}
            disabled={isTraining}
            style={{
              background: 'var(--bg2)',
              color: 'var(--text)',
              border: '1px solid var(--border2)',
              borderRadius: 8,
              padding: '7px 14px',
              fontSize: '.88rem',
              cursor: isTraining ? 'not-allowed' : 'pointer',
              minWidth: 260,
              outline: 'none',
            }}
          >
            <option value="auto">
              {modelInfo?.exists ? '⚡  Auto — use saved model (fast)' : '🆕  Auto — no saved model, train new'}
            </option>
            <option value="pretrained" disabled={!modelInfo?.exists}>
              📂  Load pre-trained model from disk
            </option>
            <option value="retrain">
              🔄  Train from scratch (full pipeline)
            </option>
          </select>

          {/* Description chip */}
          {modelMode === 'pretrained' && (
            <Badge icon="fa-bolt" color="var(--cyan)">
              Loads saved ensemble instantly — no recompute
            </Badge>
          )}
          {modelMode === 'retrain' && (
            <Badge icon="fa-redo" color="var(--orange)" bg="rgba(255,169,77,.12)">
              Runs full 3-step training pipeline (~3–5 min)
            </Badge>
          )}
          {modelMode === 'auto' && modelInfo?.exists && (
            <Badge icon="fa-bolt" color="var(--cyan)">Saved model detected</Badge>
          )}
          {modelMode === 'auto' && !modelInfo?.exists && (
            <Badge icon="fa-info-circle" color="var(--text-muted)" bg="var(--bg3)">No saved model found</Badge>
          )}
        </div>

        {/* Row 2: info boxes per mode */}
        {modelMode === 'pretrained' && modelInfo?.exists && (
          <div style={{
            background: 'var(--cyan-dim)', border: '1px solid var(--border2)',
            borderRadius: 8, padding: '10px 14px', marginBottom: '1.25rem',
            fontSize: '.85rem', color: 'var(--text-muted)',
          }}>
            <i className="fas fa-database" style={{ color: 'var(--cyan)', marginRight: 8 }} />
            <strong style={{ color: 'var(--cyan)' }}>Pre-trained model available</strong>
            {modelInfo?.cached?.ensemble_metrics && (
              <span style={{ marginLeft: 12 }}>
                Accuracy:&nbsp;
                <strong style={{ color: 'var(--cyan)' }}>
                  {modelInfo.cached.ensemble_metrics.accuracy}%
                </strong>
                &nbsp;|&nbsp;AUC:&nbsp;
                <strong style={{ color: 'var(--cyan)' }}>
                  {modelInfo.cached.ensemble_metrics.auc}%
                </strong>
              </span>
            )}
            {modelInfo?.features?.length > 0 && (
              <span style={{ marginLeft: 12 }}>
                Features:&nbsp;
                <span className="mono" style={{ color: 'var(--cyan)', fontSize: '.8rem' }}>
                  {modelInfo.features.slice(0, 5).join(', ')}{modelInfo.features.length > 5 ? ` +${modelInfo.features.length - 5} more` : ''}
                </span>
              </span>
            )}
          </div>
        )}

        {modelMode === 'retrain' && (
          <div style={{
            background: 'rgba(255,169,77,.08)', border: '1px solid rgba(255,169,77,.3)',
            borderRadius: 8, padding: '10px 14px', marginBottom: '1.25rem',
            fontSize: '.85rem', color: 'var(--text-muted)',
          }}>
            <i className="fas fa-info-circle" style={{ color: 'var(--orange)', marginRight: 8 }} />
            <strong style={{ color: 'var(--orange)' }}>Full retrain selected.</strong>
            &nbsp;Pipeline: Oversample → KNN baseline → Train 7 classifiers → C×M weight matrix → 6-config × 5-Fold CV → Best config → Save.
            &nbsp;Estimated time: <strong style={{ color: 'var(--orange)' }}>3–5 minutes.</strong>
          </div>
        )}

        {/* Row 3: action buttons */}
        <div style={{ display: 'flex', gap: '.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
          {/* Primary action */}
          {canTrain && (
            <button
              className="btn btn-primary"
              style={{ minWidth: 180 }}
              onClick={() => {
                if (modelMode === 'retrain')   runTrain(true);
                else if (modelMode === 'pretrained') runTrain(false);
                else runTrain(false); // auto
              }}
            >
              {modelMode === 'retrain' ? (
                <><i className="fas fa-redo" /> Train from Scratch</>
              ) : modelMode === 'pretrained' ? (
                <><i className="fas fa-bolt" /> Load Saved Model</>
              ) : modelInfo?.exists ? (
                <><i className="fas fa-bolt" /> Use Saved Model</>
              ) : (
                <><i className="fas fa-cogs" /> Start Training</>
              )}
            </button>
          )}

          {/* While training: cancel not possible in sync Django, show spinner */}
          {isTraining && (
            <button className="btn" disabled style={{
              display: 'flex', alignItems: 'center', gap: 8,
              background: 'var(--bg2)', color: 'var(--text-muted)',
              border: '1px solid var(--border2)', cursor: 'not-allowed',
            }}>
              <span className="spinner" style={{ width: 14, height: 14, borderWidth: 2 }} />
              Training in progress…
            </button>
          )}

          {/* Secondary: force retrain if model already exists */}
          {!isTraining && hasResult && modelMode !== 'retrain' && (
            <button
              className="btn"
              style={{ fontSize: '.82rem', color: 'var(--text-muted)', border: '1px solid var(--border2)' }}
              onClick={() => runTrain(true)}
            >
              <i className="fas fa-redo" /> Retrain from Scratch
            </button>
          )}

          {/* Toggle log panel */}
          {(isTraining || logs.length > 0) && (
            <button
              className="btn"
              style={{ fontSize: '.82rem', marginLeft: 'auto', color: 'var(--text-muted)', border: '1px solid var(--border2)' }}
              onClick={() => setShowLogs(v => !v)}
            >
              <i className={`fas fa-${showLogs ? 'eye-slash' : 'terminal'}`} />
              &nbsp;{showLogs ? 'Hide' : 'Show'} Log
            </button>
          )}
        </div>
      </div>

      {/* ═══════════════════════════════════════════════════════════════
          TRAINING PROGRESS PANEL  (visible while training or after)
      ═══════════════════════════════════════════════════════════════ */}
      {(isTraining || (logs.length > 0 && showLogs)) && (
        <div className="card fade-in" style={{ marginBottom: '1.5rem' }}>

          {/* Progress bar row */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '1rem' }}>
            <div style={{ flex: 1 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                <span style={{ fontSize: '.82rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                  {isTraining ? 'Training progress' : uiStatus === 'complete' ? 'Training complete' : 'Status'}
                </span>
                <span style={{ fontSize: '.82rem', color: isTraining ? 'var(--cyan)' : 'var(--green)', fontWeight: 700 }}>
                  {progress}%
                </span>
              </div>
              <ProgressBar pct={progress} active={isTraining} />
            </div>
            {isTraining && (
              <div style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: '.82rem', color: 'var(--orange)' }}>
                <span className="spinner" style={{ width: 14, height: 14, borderWidth: 2, borderTopColor: 'var(--orange)' }} />
                <span>Live</span>
              </div>
            )}
          </div>

          {/* Step indicators */}
          <div style={{ display: 'flex', gap: 8, marginBottom: '1rem', flexWrap: 'wrap' }}>
            {[
              { label: 'Preprocess', pct: 8 },
              { label: 'Train 7 CLFs', pct: 34 },
              { label: 'C×M Matrix', pct: 37 },
              { label: '6-Config CV', pct: 83 },
              { label: 'Best Config', pct: 86 },
              { label: 'Save Model', pct: 100 },
            ].map(step => {
              const done    = progress >= step.pct;
              const current = progress < step.pct && progress >= (step.pct - 30);
              return (
                <div key={step.label} style={{
                  display: 'flex', alignItems: 'center', gap: 5,
                  padding: '4px 10px', borderRadius: 20, fontSize: '.75rem',
                  fontWeight: 600,
                  background: done ? 'rgba(81,207,102,.12)' : current ? 'var(--cyan-dim)' : 'var(--bg3)',
                  border: `1px solid ${done ? 'var(--green)' : current ? 'var(--cyan)' : 'var(--border)'}`,
                  color: done ? 'var(--green)' : current ? 'var(--cyan)' : 'var(--text-dim)',
                  transition: 'all .4s ease',
                }}>
                  {done
                    ? <i className="fas fa-check" />
                    : current
                      ? <span className="spinner" style={{ width: 9, height: 9, borderWidth: 1.5 }} />
                      : <i className="fas fa-circle" style={{ fontSize: '.5rem' }} />
                  }
                  {step.label}
                </div>
              );
            })}
          </div>

          {/* Log panel */}
          {showLogs && <LogPanel logs={logs} logRef={logRef} />}
        </div>
      )}

      {/* ═══════════════════════════════════════════════════════════════
          SOURCE BADGE  (pre-trained vs freshly trained)
      ═══════════════════════════════════════════════════════════════ */}
      {hasResult && !isTraining && (
        <div className="card fade-in" style={{
          background: isCached ? 'var(--cyan-dim)' : 'rgba(81,207,102,.08)',
          border: `1px solid ${isCached ? 'var(--border2)' : 'rgba(81,207,102,.3)'}`,
          marginBottom: '1.5rem',
          display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: '1rem',
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, flex: 1 }}>
            <i className={`fas ${isCached ? 'fa-bolt' : 'fa-check-circle'}`}
               style={{ color: isCached ? 'var(--cyan)' : 'var(--green)', fontSize: '1.4rem' }} />
            <div>
              <div style={{ fontWeight: 700, fontSize: '1rem' }}>
                {isCached ? 'Using Pre-trained Model' : 'Training Complete — New Model Active'}
              </div>
              <div style={{ color: 'var(--text-muted)', fontSize: '.85rem' }}>
                {isCached
                  ? 'Results loaded from disk instantly. Use "Retrain from Scratch" to rebuild the model.'
                  : 'Model trained, evaluated, and saved. All results are from this training run.'}
              </div>
            </div>
          </div>
          <div style={{ display: 'flex', gap: '1.5rem', flexWrap: 'wrap' }}>
            {['accuracy', 'f1', 'auc'].map(m => (
              <div key={m} style={{ textAlign: 'center' }}>
                <div style={{ fontSize: '1.3rem', fontWeight: 800, color: isCached ? 'var(--cyan)' : 'var(--green)' }}>
                  {result?.ensemble_metrics?.[m]}%
                </div>
                <div style={{ fontSize: '.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: 1 }}>
                  {m}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ═══════════════════════════════════════════════════════════════
          RESULTS  (tabbed)
      ═══════════════════════════════════════════════════════════════ */}
      {hasResult && (
        <div className="fade-in">

          {/* Best config trophy card */}
          <div className="card" style={{ marginBottom: '1.5rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
              <i className="fas fa-trophy" style={{ color: 'var(--cyan)', fontSize: '1.6rem' }} />
              <div style={{ flex: 1 }}>
                <div style={{ fontWeight: 700, fontSize: '1.05rem', marginBottom: 4 }}>Best Configuration Found</div>
                <div style={{ display: 'flex', gap: '1.25rem', flexWrap: 'wrap' }}>
                  {[
                    { label: 'Voting', value: result.best_config?.voting?.toUpperCase() },
                    { label: 'Degree', value: result.best_config?.degree },
                    { label: 'CV Accuracy', value: `${result.best_config?.cv_mean}%` },
                    { label: 'CV ± Std', value: `± ${result.best_config?.cv_std}%` },
                    { label: 'Test Acc', value: `${result.best_config?.test_acc}%` },
                  ].map(item => (
                    <div key={item.label} style={{ display: 'flex', flexDirection: 'column' }}>
                      <span style={{ fontSize: '.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: .8 }}>
                        {item.label}
                      </span>
                      <strong style={{ color: 'var(--cyan)', fontSize: '1rem' }}>{item.value}</strong>
                    </div>
                  ))}
                </div>
              </div>
              {isCached && (
                <Badge icon="fa-bolt" color="var(--cyan)">Loaded from saved model</Badge>
              )}
            </div>
          </div>

          {/* Per-class CV cards */}
          {result.per_class_cv?.length > 0 && (
            <div className="metrics-row" style={{ marginBottom: '1.5rem' }}>
              {result.per_class_cv.map(cls => (
                <div key={cls.class_id} className={`metric-card ${cls.is_max ? 'cyan' : ''}`}>
                  <div className="metric-val">{cls.cv_acc}%</div>
                  <div className="metric-label">{cls.label}</div>
                  <div style={{ fontSize: '.73rem', color: 'var(--text-muted)', marginTop: 4 }}>± {cls.std}%</div>
                  {cls.is_max && <div style={{ fontSize: '.7rem', color: 'var(--cyan)', marginTop: 4 }}>★ Best Class</div>}
                </div>
              ))}
            </div>
          )}

          {/* Tab bar */}
          <div style={{ display: 'flex', gap: 4, marginBottom: '1.25rem', borderBottom: '1px solid var(--border)' }}>
            {[
              { id: 'metrics',    icon: 'fa-chart-bar',  label: 'Metrics' },
              { id: 'classifiers',icon: 'fa-robot',      label: 'Classifiers' },
              { id: 'tuning',     icon: 'fa-sliders-h',  label: '6-Config Tuning' },
            ].map(tab => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                style={{
                  background: 'none', border: 'none', cursor: 'pointer',
                  padding: '8px 16px',
                  color: activeTab === tab.id ? 'var(--cyan)' : 'var(--text-muted)',
                  fontWeight: activeTab === tab.id ? 700 : 400,
                  fontSize: '.88rem',
                  borderBottom: `2px solid ${activeTab === tab.id ? 'var(--cyan)' : 'transparent'}`,
                  marginBottom: -1,
                  transition: 'all .2s',
                }}
              >
                <i className={`fas ${tab.icon}`} style={{ marginRight: 6 }} />
                {tab.label}
              </button>
            ))}
          </div>

          {/* ── Tab: Metrics ── */}
          {activeTab === 'metrics' && (
            <div className="fade-in">
              <div className="table-wrap" style={{ marginBottom: '1.5rem' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>KNN Baseline</th>
                      <th>Voting Ensemble</th>
                      <th>Gain</th>
                    </tr>
                  </thead>
                  <tbody>
                    {METRIC_COLS.map(m => (
                      <MetricRow
                        key={m}
                        label={m}
                        base={result.baseline_metrics?.[m] ?? '—'}
                        ens={result.ensemble_metrics?.[m] ?? '—'}
                      />
                    ))}
                  </tbody>
                </table>
              </div>

              {result.dashboard_chart && (
                <ChartImage
                  b64={result.dashboard_chart}
                  title="Full 6-Panel Performance Dashboard"
                  icon="fa-tachometer-alt"
                />
              )}
            </div>
          )}

          {/* ── Tab: Classifiers ── */}
          {activeTab === 'classifiers' && result.individual_models && (
            <div className="fade-in">
              <div className="table-wrap" style={{ marginBottom: '1.5rem' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Model</th>
                      <th>Accuracy</th>
                      <th>F1 Score</th>
                      <th>In Ensemble</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...result.individual_models]
                      .sort((a, b) => b.accuracy - a.accuracy)
                      .map((m, i) => (
                        <tr key={m.key} style={m.selected ? { background: 'rgba(0,212,255,.04)' } : {}}>
                          <td className="mono" style={{ color: 'var(--text-dim)' }}>{i + 1}</td>
                          <td style={{ fontWeight: 600 }}>
                            {m.selected && (
                              <i className="fas fa-star" style={{ color: 'var(--cyan)', marginRight: 6, fontSize: '.75rem' }} />
                            )}
                            {m.name}
                          </td>
                          <td className="mono">
                            <span style={{
                              display: 'inline-block',
                              width: `${m.accuracy}%`, maxWidth: '100%',
                              background: 'var(--cyan-dim)',
                              borderRadius: 4, padding: '2px 8px',
                              color: 'var(--cyan)', fontWeight: 600, fontSize: '.85rem',
                            }}>
                              {m.accuracy}%
                            </span>
                          </td>
                          <td className="mono">{m.f1}%</td>
                          <td style={{ color: m.selected ? 'var(--green)' : 'var(--text-dim)', fontWeight: 600 }}>
                            {m.selected ? '✓ Selected' : '—'}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
              <div className="info-box" style={{ marginBottom: '1rem' }}>
                <i className="fas fa-info-circle" />
                <p>
                  <strong>Top 5 by macro F1</strong> are selected for the ensemble.
                  All 7 contribute to the C×M adaptive weight matrix. Each model receives
                  a different weight per class based on its per-class F1 score.
                </p>
              </div>
            </div>
          )}

          {/* ── Tab: 6-Config Tuning ── */}
          {activeTab === 'tuning' && result.tuning_results && (
            <div className="fade-in">
              {/* Visual config grid */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: '1rem', marginBottom: '1.5rem' }}>
                {result.tuning_results.map((r, i) => (
                  <div key={i} style={{
                    background: r.is_best ? 'var(--cyan-dim)' : 'var(--bg2)',
                    border: `1px solid ${r.is_best ? 'var(--cyan)' : 'var(--border)'}`,
                    borderRadius: 10, padding: '1rem',
                    position: 'relative',
                    transition: 'all .2s',
                  }}>
                    {r.is_best && (
                      <span style={{
                        position: 'absolute', top: -10, right: 10,
                        background: 'var(--cyan)', color: 'var(--bg)',
                        borderRadius: 12, padding: '2px 10px', fontSize: '.7rem', fontWeight: 700,
                      }}>
                        🏆 BEST
                      </span>
                    )}
                    <div style={{ fontWeight: 700, color: r.is_best ? 'var(--cyan)' : 'var(--text)', marginBottom: 8, fontSize: '.9rem' }}>
                      {r.voting.charAt(0).toUpperCase() + r.voting.slice(1)} / Degree {r.degree}
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px 0', fontSize: '.8rem' }}>
                      <span style={{ color: 'var(--text-muted)' }}>CV Acc</span>
                      <span className="mono" style={{ color: r.is_best ? 'var(--cyan)' : 'var(--text)', fontWeight: r.is_best ? 700 : 400 }}>
                        {r.cv_mean}%
                      </span>
                      <span style={{ color: 'var(--text-muted)' }}>± Std</span>
                      <span className="mono">{r.cv_std}%</span>
                      <span style={{ color: 'var(--text-muted)' }}>Test Acc</span>
                      <span className="mono">{r.test_acc}%</span>
                    </div>
                  </div>
                ))}
              </div>

              {/* Table view */}
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr><th>Voting</th><th>Degree</th><th>CV Acc</th><th>± Std</th><th>Test Acc</th><th>Status</th></tr>
                  </thead>
                  <tbody>
                    {result.tuning_results.map((r, i) => (
                      <tr key={i} style={r.is_best ? { background: 'var(--cyan-dim)' } : {}}>
                        <td style={{ textTransform: 'capitalize', fontWeight: 600 }}>{r.voting}</td>
                        <td className="mono">{r.degree}</td>
                        <td className="mono" style={{ color: 'var(--cyan)', fontWeight: r.is_best ? 700 : 400 }}>{r.cv_mean}%</td>
                        <td className="mono">± {r.cv_std}%</td>
                        <td className="mono">{r.test_acc}%</td>
                        <td style={{ color: r.is_best ? 'var(--cyan)' : 'var(--text-muted)' }}>
                          {r.is_best ? '🏆 Best' : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

        </div>
      )}
    </div>
  );
}
