import React, { useState, useRef } from 'react';
import { analyzeImage } from '../api';
import ResultCard from './ResultCard';

export default function UploadPage({ onResult, result }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [localResult, setLocalResult] = useState(result);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef();

  function handleFile(f) {
    if (!f) return;
    if (!f.type.startsWith('image/')) {
      setError('Please select an image file (JPEG, PNG, etc.)');
      return;
    }
    setFile(f);
    setError(null);
    setLocalResult(null);
    const reader = new FileReader();
    reader.onload = (e) => setPreview(e.target.result);
    reader.readAsDataURL(f);
  }

  function onDrop(e) {
    e.preventDefault();
    setDragOver(false);
    handleFile(e.dataTransfer.files[0]);
  }

  async function handleAnalyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await analyzeImage(file);
      setLocalResult(res);
      onResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setFile(null);
    setPreview(null);
    setLocalResult(null);
    setError(null);
  }

  return (
    <div>
      <div
        className={`upload-zone${dragOver ? ' drag-over' : ''}`}
        onClick={() => inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          style={{ display: 'none' }}
          onChange={(e) => handleFile(e.target.files[0])}
        />
        {preview ? (
          <img src={preview} alt="preview" className="preview-img" />
        ) : (
          <>
            <div style={{ fontSize: '3rem' }}>📁</div>
            <p>Drag & drop an image here, or click to select</p>
            <p>Supports JPEG, PNG, BMP, WebP</p>
          </>
        )}
      </div>

      {error && <div className="error-box">⚠️ {error}</div>}

      <div style={{ marginTop: 16, display: 'flex', gap: 12 }}>
        <button
          className="btn btn-primary"
          disabled={!file || loading}
          onClick={handleAnalyze}
        >
          {loading ? 'Analyzing…' : 'Analyze Image'}
        </button>
        {(file || localResult) && (
          <button className="btn btn-secondary" onClick={handleReset}>
            Reset
          </button>
        )}
      </div>

      {loading && <div className="loading">⏳ Running quality analysis…</div>}

      {localResult && !loading && <ResultCard result={localResult} />}
    </div>
  );
}
