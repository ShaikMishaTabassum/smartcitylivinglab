import React, { useState } from 'react';
import UploadPage from './components/UploadPage';
import HistoryPage from './components/HistoryPage';
import DetailPage from './components/DetailPage';
import './App.css';

export default function App() {
  const [view, setView] = useState('upload'); // 'upload' | 'history' | 'detail'
  const [result, setResult] = useState(null);
  const [detailId, setDetailId] = useState(null);

  return (
    <div className="app">
      <header className="app-header">
        <h1>🔍 Image Quality Detector</h1>
        <nav>
          <button
            className={view === 'upload' ? 'active' : ''}
            onClick={() => setView('upload')}
          >Analyze</button>
          <button
            className={view === 'history' ? 'active' : ''}
            onClick={() => setView('history')}
          >History</button>
        </nav>
      </header>

      <main className="app-main">
        {view === 'upload' && (
          <UploadPage
            onResult={(r) => { setResult(r); }}
            result={result}
          />
        )}
        {view === 'history' && (
          <HistoryPage
            onDetail={(id) => { setDetailId(id); setView('detail'); }}
          />
        )}
        {view === 'detail' && (
          <DetailPage
            id={detailId}
            onBack={() => setView('history')}
          />
        )}
      </main>
    </div>
  );
}
