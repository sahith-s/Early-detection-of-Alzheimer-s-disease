import React from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import { useApp } from '../context/AppContext';
import { authAPI } from '../api/client';

const steps = [
  { path:'/dashboard/dataset',   icon:'fa-database',    label:'Load Dataset',       step:1, section:'Data Pipeline' },
  { path:'/dashboard/features',  icon:'fa-layer-group', label:'NCA-F Extraction',   step:2, section:null },
  { path:'/dashboard/runml',     icon:'fa-cogs',        label:'Run ML & Tune',      step:3, section:'ML Models' },
  { path:'/dashboard/shap',      icon:'fa-chart-bar',   label:'SHAP Analysis',      step:4, section:'Explainability' },
  { path:'/dashboard/predict',   icon:'fa-file-csv',    label:'Batch Predict + LIME', step:5, section:'Prediction' },
  { path:'/dashboard/single',    icon:'fa-stethoscope', label:'Single Patient + LIME', step:6, section:null },
];

export default function Sidebar() {
  const { user, setUser, pipelineStep } = useApp();
  const navigate = useNavigate();

  const handleLogout = async () => {
    await authAPI.logout().catch(() => {});
    setUser(null);
    navigate('/');
  };

  let currentSection = null;
  return (
    <aside className="sidebar">
      <div className="sidebar-logo">
        <i className="fas fa-brain" />
        <span>AlzheimerAI</span>
      </div>

      {user && (
        <div className="sidebar-user">
          <div className="user-avatar"><i className="fas fa-user-md" /></div>
          <div>
            <span className="user-name">{user}</span>
            <span className="user-role">Medical User</span>
          </div>
        </div>
      )}

      <nav style={{ flex: 1, paddingTop: '.5rem' }}>
        {steps.map(s => {
          const sec = s.section;
          const showSec = sec && sec !== currentSection;
          if (showSec) currentSection = sec;
          const done = pipelineStep >= s.step;
          const cls  = done && pipelineStep > s.step ? 'done' : '';
          return (
            <React.Fragment key={s.path}>
              {showSec && <div className="nav-section">{sec}</div>}
              <NavLink
                to={s.path}
                className={({ isActive }) => `nav-link ${cls} ${isActive ? 'active' : ''}`}
              >
                <i className={`fas ${s.icon}`} />
                <span>{s.label}</span>
                <span className="step-badge">{s.step}</span>
              </NavLink>
            </React.Fragment>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <button className="nav-link" onClick={handleLogout} style={{ width:'100%', background:'none', border:'none', cursor:'pointer', color:'var(--red)' }}>
          <i className="fas fa-sign-out-alt" />
          <span>Logout</span>
        </button>
      </div>
    </aside>
  );
}
