import React from 'react';
import { Link } from 'react-router-dom';

export default function Landing() {
  return (
    <div className="landing">
      <nav className="landing-nav">
        <div className="nav-logo"><i className="fas fa-brain" /><span>AlzheimerAI</span></div>
        <div className="nav-actions">
          <Link to="/login" className="btn btn-outline">Login</Link>
          <Link to="/register" className="btn btn-primary">Register</Link>
        </div>
      </nav>

      <div className="hero-section">
        <div className="hero-left fade-in">
          <div className="hero-tag"><i className="fas fa-microscope" /> AI-Powered Clinical Diagnostics</div>
          <h1 className="hero-title">
            Alzheimer's Disease<br /><span className="accent">Early Detection</span>
          </h1>
          <p className="hero-sub">
            Voting-based ensemble of 7 machine learning models with NCA-F supervised feature
            selection, SHAP & LIME explainability — built for clinical decision support.
          </p>
          <div className="hero-btns">
            <Link to="/login"    className="btn btn-primary btn-lg"><i className="fas fa-sign-in-alt" /> Get Started</Link>
            <Link to="/register" className="btn btn-outline btn-lg"><i className="fas fa-user-plus" /> Register</Link>
          </div>
        </div>

        <div className="hero-right fade-in" style={{ animationDelay: '.15s' }}>
          <div className="stats-card">
            <div className="stats-brain"><i className="fas fa-brain" /></div>
            <div className="stats-grid">
              <div className="stat-item"><div className="stat-num">7</div><div className="stat-label">Base Models</div></div>
              <div className="stat-item"><div className="stat-num">93%</div><div className="stat-label">Ensemble Accuracy</div></div>
              <div className="stat-item"><div className="stat-num">NCA-F</div><div className="stat-label">Feature Selection</div></div>
              <div className="stat-item"><div className="stat-num">SHAP</div><div className="stat-label">Explainability</div></div>
            </div>
          </div>
        </div>
      </div>

      <div className="features-bar">
        {[
          { icon:'fa-project-diagram', h:'Voting Ensemble',   p:'Hard & Soft voting with auto weight tuning across 6 configurations' },
          { icon:'fa-sliders-h',       h:'NCA-F Features',    p:'Supervised NCA + correlation filtration — true class-aware feature selection' },
          { icon:'fa-chart-bar',       h:'SHAP + LIME',       p:'TreeExplainer, KernelExplainer and perturbation-based local explanations' },
          { icon:'fa-stethoscope',     h:'Single Patient',    p:'Enter patient values and get instant prediction with explainability' },
        ].map(f => (
          <div className="feat-item" key={f.h}>
            <i className={`fas ${f.icon}`} /><h4>{f.h}</h4><p>{f.p}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
