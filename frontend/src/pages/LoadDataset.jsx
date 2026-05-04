import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { datasetAPI } from '../api/client';
import { useApp } from '../context/AppContext';
import ChartImage from '../components/ChartImage';

export default function LoadDataset() {
  const [file,    setFile]    = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState('');
  const [result,  setResult]  = useState(null);
  const [drag,    setDrag]    = useState(false);
  const { setPipelineStep }   = useApp();
  const nav = useNavigate();

  const handleFile = f => { if(f && f.name.endsWith('.csv')) setFile(f); };
  const submit = async () => {
    if (!file) return;
    setLoading(true); setError('');
    try {
      const { data } = await datasetAPI.upload(file);
      setResult(data);
      setPipelineStep(s => Math.max(s, 1));
    } catch(e) { setError(e.response?.data?.error || 'Upload failed'); }
    finally { setLoading(false); }
  };

  return (
    <div className="fade-in">
      <h2 className="page-title">Load Dataset</h2>
      <p className="page-sub">Upload the Kaggle Alzheimer's dataset CSV to begin the pipeline.</p>

      {error && <div className="alert alert-error"><i className="fas fa-exclamation-circle" /> {error}</div>}

      <div className="card" style={{maxWidth:600}}>
        <div
          className={`upload-zone ${drag ? 'drag' : ''}`}
          onDragOver={e=>{e.preventDefault();setDrag(true)}}
          onDragLeave={()=>setDrag(false)}
          onDrop={e=>{e.preventDefault();setDrag(false);handleFile(e.dataTransfer.files[0])}}
        >
          <i className="fas fa-file-csv" />
          <h4>{file ? file.name : 'Drop CSV here or click to browse'}</h4>
          <p>{file ? `${(file.size/1024).toFixed(1)} KB` : 'Accepts .csv files only'}</p>
          <input type="file" accept=".csv" onChange={e=>handleFile(e.target.files[0])} />
        </div>
        {file && <div className="file-selected"><i className="fas fa-check" /> {file.name}</div>}
        <button className="btn btn-primary" style={{marginTop:'1rem',width:'100%'}} onClick={submit} disabled={!file||loading}>
          {loading ? <><span className="spinner" style={{width:16,height:16,borderWidth:2}} /> Uploading…</> : <><i className="fas fa-upload" /> Upload & Preview</>}
        </button>
      </div>

      {result && (
        <div className="fade-in">
          <div className="metrics-row" style={{marginTop:'1.5rem'}}>
            <div className="metric-card cyan"><div className="metric-val">{result.records}</div><div className="metric-label">Total Records</div></div>
            <div className="metric-card purple"><div className="metric-val">{result.columns}</div><div className="metric-label">Columns</div></div>
            <div className="metric-card orange"><div className="metric-val">{result.missing_values}</div><div className="metric-label">Missing Values</div></div>
            {Object.entries(result.class_distribution || {}).map(([lbl,cnt]) => (
              <div key={lbl} className="metric-card green">
                <div className="metric-val">{cnt}</div>
                <div className="metric-label">{lbl}</div>
              </div>
            ))}
          </div>

          <div className="section-sub"><i className="fas fa-table" /> Dataset Preview (first 50 rows)</div>
          <div className="table-wrap" style={{maxHeight:320, overflowY:'auto'}}>
            <table className="data-table">
              <thead><tr>{result.column_names.map(c=><th key={c}>{c}</th>)}</tr></thead>
              <tbody>
                {result.preview_rows.map((row,i)=>(
                  <tr key={i}>{row.map((v,j)=><td key={j}>{v}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="alert alert-success" style={{marginTop:'1rem'}}>
            <i className="fas fa-check-circle" />
            Dataset loaded! Proceed to <strong>NCA-F Feature Extraction</strong>.
          </div>
          <button className="btn btn-primary" onClick={()=>nav('/dashboard/features')}>
            Next: Feature Extraction <i className="fas fa-arrow-right" />
          </button>
        </div>
      )}
    </div>
  );
}
