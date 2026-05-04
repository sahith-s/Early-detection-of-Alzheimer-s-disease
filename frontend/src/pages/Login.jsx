import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { authAPI } from '../api/client';
import { useApp } from '../context/AppContext';

export default function Login() {
  const [form,    setForm]    = useState({ username:'', password:'' });
  const [error,   setError]   = useState('');
  const [loading, setLoading] = useState(false);
  const { setUser } = useApp();
  const nav = useNavigate();

  const submit = async (e) => {
    e.preventDefault(); setError(''); setLoading(true);
    try {
      const { data } = await authAPI.login(form);
      setUser(data.username);
      nav('/dashboard');
    } catch (err) {
      setError(err.response?.data?.error || 'Login failed');
    } finally { setLoading(false); }
  };

  return (
    <div className="auth-wrap">
      <div className="auth-panel">
        <div className="auth-brand">
          <i className="fas fa-brain" />
          <h2>AlzheimerAI</h2>
          <p>Voting Ensemble Detection with NCA-F Feature Selection & SHAP/LIME Explainability</p>
        </div>
      </div>
      <div className="auth-form-wrap">
        <div className="auth-card fade-in">
          <h2><i className="fas fa-sign-in-alt" /> Welcome Back</h2>
          <p className="auth-sub">Sign in to access the detection pipeline</p>
          {error && <div className="alert alert-error"><i className="fas fa-exclamation-circle" /> {error}</div>}
          <form onSubmit={submit}>
            <div className="form-group">
              <label><i className="fas fa-user" /> Username</label>
              <input className="form-control" value={form.username}
                onChange={e => setForm({...form, username: e.target.value})} required placeholder="Enter username" />
            </div>
            <div className="form-group">
              <label><i className="fas fa-lock" /> Password</label>
              <input type="password" className="form-control" value={form.password}
                onChange={e => setForm({...form, password: e.target.value})} required placeholder="Enter password" />
            </div>
            <button className="btn-submit" type="submit" disabled={loading}>
              {loading ? <><span className="spinner" style={{width:16,height:16,borderWidth:2}} /> Signing in…</> : <><i className="fas fa-sign-in-alt" /> Sign In</>}
            </button>
          </form>
          <p className="auth-footer">Don't have an account? <Link to="/register">Register</Link></p>
          <p className="auth-footer" style={{marginTop:'.4rem'}}><Link to="/">← Back to Home</Link></p>
        </div>
      </div>
    </div>
  );
}
