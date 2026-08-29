import React, { useState, useEffect } from 'react';
import { fetchHistory } from '../api';

const LABEL_COLORS = {
  ACCEPTABLE: '#10b981',
  DEGRADED:   '#f59e0b',
  DEFECTIVE:  '#ef4444',
};

export default function HistoryPage({ onDetail }) {
  const [data, setData] = useState(null);
  const [page, setPage] = useState(1);
  const [error, setError] = useState(null);

  useEffect(() => {
    setError(null);
    fetchHistory(page, 20)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [page]);

  if (error) return <div className="error-box">⚠️ {error}</div>;
  if (!data) return <div className="loading">Loading history…</div>;

  const totalPages = Math.ceil(data.total / data.page_size);

  return (
    <div>
      <h2 style={{ marginBottom: 16, fontSize: '1.1rem' }}>
        Analysis History ({data.total} total)
      </h2>

      {data.results.length === 0 ? (
        <p style={{ color: '#888' }}>No analyses yet. Upload an image to get started.</p>
      ) : (
        <>
          <table className="history-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Filename</th>
                <th>Score</th>
                <th>Label</th>
                <th>Issues</th>
                <th>Date</th>
              </tr>
            </thead>
            <tbody>
              {data.results.map((r) => (
                <tr key={r.id} onClick={() => onDetail(r.id)}>
                  <td>{r.id}</td>
                  <td style={{ maxWidth: 180, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {r.filename}
                  </td>
                  <td><strong>{r.quality_score}</strong></td>
                  <td>
                    <span
                      className={`label-badge ${r.quality_label}`}
                      style={{ color: LABEL_COLORS[r.quality_label] }}
                    >
                      {r.quality_label}
                    </span>
                  </td>
                  <td>{r.issues.length}</td>
                  <td style={{ color: '#888', fontSize: '0.82rem' }}>
                    {new Date(r.timestamp).toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {totalPages > 1 && (
            <div className="pagination">
              <button
                className="btn btn-secondary"
                disabled={page <= 1}
                onClick={() => setPage(p => p - 1)}
              >← Prev</button>
              <span style={{ padding: '8px 16px' }}>Page {page} / {totalPages}</span>
              <button
                className="btn btn-secondary"
                disabled={page >= totalPages}
                onClick={() => setPage(p => p + 1)}
              >Next →</button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
