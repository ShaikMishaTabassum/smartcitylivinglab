import React from 'react';

const SCORE_COLORS = {
  ACCEPTABLE: '#10b981',
  DEGRADED:   '#f59e0b',
  DEFECTIVE:  '#ef4444',
};

export default function ResultCard({ result }) {
  const { quality_score, quality_label, issues, filename, timestamp } = result;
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
    </div>
  );
}
