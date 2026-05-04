import React from 'react';

export default function ChartImage({ b64, title, icon = 'fa-chart-line' }) {
  if (!b64) return null;
  return (
    <div className="chart-wrap">
      {title && (
        <h4><i className={`fas ${icon}`} /> {title}</h4>
      )}
      <img src={`data:image/png;base64,${b64}`} alt={title || 'chart'} className="chart-img" />
    </div>
  );
}
