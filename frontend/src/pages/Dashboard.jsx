import React from 'react';
import { useNavigate } from 'react-router-dom';
import { useApp } from '../context/AppContext';

const STEPS = [
  { num:1, label:'Load Dataset',      path:'/dashboard/dataset',  icon:'fa-database'  },
  { num:2, label:'NCA-F Extraction',  path:'/dashboard/features', icon:'fa-layer-group'},
  { num:3, label:'Run ML & Tune',     path:'/dashboard/runml',    icon:'fa-cogs'       },
  { num:4, label:'SHAP Analysis',     path:'/dashboard/shap',     icon:'fa-chart-bar'  },
  { num:5, label:'LIME Analysis',     path:'/dashboard/lime',     icon:'fa-microscope' },
  { num:6, label:'Predict',           path:'/dashboard/predict',  icon:'fa-stethoscope'},
];

export default function Dashboard() {
  const { user, pipelineStep } = useApp();
  const nav = useNavigate();
  return (
    <div className="fade-in">
      <h2 className="page-title">Welcome, {user || 'User'} 👋</h2>
      <p className="page-sub">Follow the 6-step pipeline below to detect Alzheimer's disease using the voting ensemble.</p>

      <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fill,minmax(260px,1fr))',gap:'1rem',marginBottom:'2rem'}}>
        {STEPS.map(s => {
          const done   = pipelineStep >= s.num;
          const active = pipelineStep + 1 === s.num;
          return (
            <div
              key={s.num}
              className="card"
              style={{
                cursor:'pointer',
                borderColor: done ? 'var(--green)' : active ? 'var(--cyan)' : 'var(--border)',
                background: active ? 'var(--cyan-dim)' : 'var(--surface)',
                transition:'all .2s',
              }}
              onClick={() => nav(s.path)}
              onMouseEnter={e=>e.currentTarget.style.transform='translateY(-2px)'}
              onMouseLeave={e=>e.currentTarget.style.transform='none'}
            >
              <div style={{display:'flex',alignItems:'center',gap:'1rem'}}>
                <div style={{
                  width:44, height:44, borderRadius:'50%', flexShrink:0,
                  background: done ? 'rgba(81,207,102,.15)' : active ? 'var(--cyan-dim)' : 'var(--bg3)',
                  border: `2px solid ${done ? 'var(--green)' : active ? 'var(--cyan)' : 'var(--border)'}`,
                  display:'flex', alignItems:'center', justifyContent:'center',
                  fontSize:'1.1rem', color: done ? 'var(--green)' : active ? 'var(--cyan)' : 'var(--text-muted)',
                }}>
                  {done ? <i className="fas fa-check" /> : <span className="mono" style={{fontSize:'.9rem',fontWeight:700}}>{s.num}</span>}
                </div>
                <div>
                  <div style={{fontWeight:600,fontSize:'.95rem'}}>{s.label}</div>
                  <div style={{fontSize:'.75rem',color: done?'var(--green)':active?'var(--cyan)':'var(--text-muted)'}}>
                    {done ? '✓ Complete' : active ? 'Next step →' : 'Pending'}
                  </div>
                </div>
                <i className={`fas ${s.icon}`} style={{marginLeft:'auto',color:'var(--text-dim)',fontSize:'1.2rem'}} />
              </div>
            </div>
          );
        })}
      </div>

      <div className="info-box">
        <i className="fas fa-lightbulb" />
        <p>
          <b>Tip:</b> The pipeline is sequential — each step depends on the previous one.
          Dataset must be loaded before Feature Extraction, which must run before ML Training.
          Predictions work after training and persist across sessions via saved model artefacts.
        </p>
      </div>
    </div>
  );
}
