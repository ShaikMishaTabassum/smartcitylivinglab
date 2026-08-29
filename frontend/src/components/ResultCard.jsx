import React from 'react';

const SCORE_COLORS = {
  ACCEPTABLE: '#10b981',
  DEGRADED:   '#f59e0b',
  DEFECTIVE:  '#ef4444',
};

const FEATURE_LABELS = {
  laplacian_variance: 'Sharpness (Laplacian)',
  dark_ratio:         'Dark pixel ratio',
  bright_ratio:       'Bright pixel ratio',
  mean_brightness:    'Mean brightness',
  contrast:           'RMS contrast',
  saturation:         'Mean saturation',
  noise_energy:       'Noise energy',
  entropy:            'Entropy',
  corrupted:          'Corrupted flag',
};

export default function ResultCard({ result, showFeatures = false }) {
  const { quality_score, quality_label, issues, filename, timestamp, raw_features, model_probabilities } = result;
  const color = SCORE_COLORS[quality_label] || '#6b7280';

  return (
    <div className="result-card">
      <div className="score-row">
        <div className="score-circle" style={{ background: color }}>
          {quality_score}
        </div>
        <div>
          <span className={`label-badge ${quality_label}`}>{quality_label}</span>
          {filename && <div style={{ marginTop: 6, color: '#888', fontSize: '0.85rem' }}>{filename}</div>}
          {timestamp && <div style={{ color: '#bbb', fontSize: '0.8rem' }}>{new Date(timestamp).toLocaleString()}</div>}
          {model_probabilities && (
            <div style={{ marginTop: 6, fontSize: '0.78rem', color: '#999' }}>
              Model confidence — {Object.entries(model_probabilities).map(([k,v]) =>
                `${k}: ${(v*100).toFixed(0)}%`
              ).join('  |  ')}
            </div>
          )}
        </div>
      </div>

      <h3 style={{ marginBottom: 10, fontSize: '1rem', color: '#444' }}>
        {issues.length === 0 ? '✅ No issues detected' : `Issues detected (${issues.length})`}
      </h3>

      <div className="issues-list">
        {issues.map((issue, i) => (
          <div key={i} className="issue-item">
            <span className="issue-type">⚠ {issue.type.replace(/_/g, ' ')}</span>
            <div className="issue-right">
              <span className={`sev-${issue.severity}`}>{issue.severity}</span>
              <span style={{ color: '#888' }}>{(issue.confidence * 100).toFixed(0)}% confidence</span>
            </div>
          </div>
        ))}
      </div>

      {raw_features && (
        <details style={{ marginTop: 16 }}>
          <summary style={{ cursor: 'pointer', color: '#6b7280', fontSize: '0.85rem', userSelect: 'none' }}>
            📊 Image statistics (raw features)
          </summary>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem', marginTop: 8 }}>
            <tbody>
              {Object.entries(raw_features).map(([k, v]) => (
                <tr key={k}>
                  <td style={{ padding: '3px 8px', color: '#555', fontWeight: 600 }}>
                    {FEATURE_LABELS[k] || k}
                  </td>
                  <td style={{ padding: '3px 8px', color: '#333' }}>
                    {typeof v === 'number' ? v.toFixed(4) : String(v)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </div>
  );
}
