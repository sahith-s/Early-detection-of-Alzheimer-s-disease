import React from 'react';

export default function DataTable({ columns, rows, bestRowFn }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>{columns.map(c => <th key={c}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className={bestRowFn && bestRowFn(row, i) ? 'best' : ''}>
              {columns.map(c => <td key={c}>{row[c] ?? row[columns.indexOf(c)] ?? ''}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
