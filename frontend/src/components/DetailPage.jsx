import React, { useState, useEffect } from 'react';
import { fetchAnalysis } from '../api';
import ResultCard from './ResultCard';

export default function DetailPage({ id, onBack }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!id) return;
    fetchAnalysis(id)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [id]);

  return (
    <div>
      <div className="detail-back">
        <button className="btn btn-secondary" onClick={onBack}>← Back to History</button>
      </div>
      {error && <div className="error-box">⚠️ {error}</div>}
      {!data && !error && <div className="loading">Loading…</div>}
      {data && <ResultCard result={data} />}
      {data && data.raw_features && (
        <div className="result-card" style={{ marginTop: 16 }}>
          <h3 style={{ marginBottom: 12, fontSize: '1rem' }}>Raw Features</h3>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
            <tbody>
              {Object.entries(data.raw_features).map(([k, v]) => (
                <tr key={k}>
                  <td style={{ padding: '4px 8px', fontWeight: 600, color: '#555' }}>{k}</td>
                  <td style={{ padding: '4px 8px' }}>
                    {typeof v === 'number' ? v.toFixed(4) : String(v)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
