const BASE_URL = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000';

export async function analyzeImage(file) {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${BASE_URL}/analyze`, { method: 'POST', body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchHistory(page = 1, pageSize = 20) {
  const res = await fetch(`${BASE_URL}/analyses?page=${page}&page_size=${pageSize}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchAnalysis(id) {
  const res = await fetch(`${BASE_URL}/analyses/${id}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
