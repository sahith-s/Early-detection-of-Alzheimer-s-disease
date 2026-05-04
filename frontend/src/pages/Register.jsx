import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { authAPI } from '../api/client';

export default function Register() {
  const [form, setForm] = useState({ username:'', password:'', contact:'', email:'', address:'' });
  const [error,   setError]   = useState('');
  const [success, setSuccess] = useState('');
  const [loading, setLoading] = useState(false);
  const nav = useNavigate();

  const upd = k => e => setForm({...form, [k]: e.target.value});
  const submit = async (e) => {
    e.preventDefault(); setError(''); setSuccess(''); setLoading(true);
    try {
      await authAPI.register(form);
      setSuccess('Registration successful! Redirecting to login…');
      setTimeout(() => nav('/login'), 1500);
    } catch (err) {
      setError(err.response?.data?.error || 'Registration failed');
    } finally { setLoading(false); }
  };

  return (
    <div className="auth-wrap">
      <div className="auth-panel">
        <div className="auth-brand">
          <i className="fas fa-brain" />
          <h2>AlzheimerAI</h2>
          <p>Create your account to access the Alzheimer's detection platform</p>
        </div>
      </div>
      <div className="auth-form-wrap">
        <div className="auth-card fade-in" style={{maxWidth:520}}>
          <h2><i className="fas fa-user-plus" /> Create Account</h2>
          <p className="auth-sub">Fill in your details to register</p>
          {error   && <div className="alert alert-error"><i className="fas fa-exclamation-circle" /> {error}</div>}
          {success && <div className="alert alert-success"><i className="fas fa-check-circle" /> {success}</div>}
          <form onSubmit={submit}>
            <div className="form-row">
              <div className="form-group">
                <label><i className="fas fa-user" /> Username</label>
                <input className="form-control" value={form.username} onChange={upd('username')} required placeholder="Username" />
              </div>
              <div className="form-group">
                <label><i className="fas fa-lock" /> Password</label>
                <input type="password" className="form-control" value={form.password} onChange={upd('password')} required placeholder="Password" />
              </div>
            </div>
            <div className="form-row">
              <div className="form-group">
                <label><i className="fas fa-phone" /> Contact</label>
                <input className="form-control" value={form.contact} onChange={upd('contact')} placeholder="Phone number" />
              </div>
              <div className="form-group">
                <label><i className="fas fa-envelope" /> Email</label>
                <input type="email" className="form-control" value={form.email} onChange={upd('email')} placeholder="Email address" />
              </div>
            </div>
            <div className="form-group">
              <label><i className="fas fa-map-marker-alt" /> Address</label>
              <textarea className="form-control" value={form.address} onChange={upd('address')} rows={2} placeholder="Address" />
            </div>
            <button className="btn-submit" type="submit" disabled={loading}>
              {loading ? <><span className="spinner" style={{width:16,height:16,borderWidth:2}} /> Registering…</> : <><i className="fas fa-user-plus" /> Create Account</>}
            </button>
          </form>
          <p className="auth-footer">Already have an account? <Link to="/login">Login</Link></p>
          <p className="auth-footer" style={{marginTop:'.4rem'}}><Link to="/">← Back to Home</Link></p>
        </div>
      </div>
    </div>
  );
}
