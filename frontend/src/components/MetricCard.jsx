import React from 'react';

export default function MetricCard({ value, label, color = 'cyan', icon, decimals = 1 }) {
  const display = typeof value === 'number' ? value.toFixed(decimals) : value;
  return (
    <div className={`metric-card ${color}`}>
      {icon && <i className={`fas ${icon}`} style={{ fontSize:'1.2rem', marginBottom:'.4rem', display:'block', opacity:.7 }} />}
      <div className="metric-val">{display}{typeof value === 'number' && label?.includes('%') ? '%' : ''}</div>
      <div className="metric-label">{label}</div>
    </div>
  );
}
