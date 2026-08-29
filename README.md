# Image Quality & Defect Detection App

AI-powered image quality analysis using classical computer vision (OpenCV) + a locally-trained
RandomForest classifier. No external APIs, no API keys — runs entirely offline.

---

## Quick Start (Docker Compose)

```bash
git clone <repo>
cd smartcitylivinglab
docker compose up --build
```

- **Frontend**: http://localhost:3000  
- **Backend API**: http://localhost:8000  
- **API Docs (Swagger)**: http://localhost:8000/docs

The backend Dockerfile runs `python train_model.py` at image build time, so the model is
already trained when the container starts. No extra steps needed.

---

## Local Development

### Backend

```bash
cd backend
pip install -r requirements.txt
python train_model.py          # trains model, saves model.pkl
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm start                      # runs on http://localhost:3000
```

---

## Model Training

`train_model.py` generates a fully synthetic dataset (no internet access required):

1. **Clean images** — gradients, solid colors, checkerboards, circles (PIL/numpy)
2. **Degradations applied programmatically**:
   - `ACCEPTABLE` → mild or no degradation
   - `DEGRADED` → moderate blur (radius 2–5), noise (σ 20–50), under/over-exposure
   - `DEFECTIVE` → heavy blur (radius 8–20), heavy noise (σ 70–120), extreme exposure, or truncated JPEG bytes (corruption)
3. **Features extracted per image** (see `feature_extraction.py`):
   - `laplacian_variance` — sharpness (low = blurry)
   - `dark_ratio` / `bright_ratio` — exposure
   - `mean_brightness` — overall brightness
   - `noise_energy` — high-frequency energy
   - `entropy` — information content (low = possibly corrupt)
   - `corrupted` — boolean flag for undecodable images
4. **RandomForestClassifier** (200 trees, max_depth=12) trained on 450 samples (150/class)
5. Saved to `model.pkl` via joblib

---

## API Reference

### `POST /analyze`

Upload an image for quality analysis.

**Request**: `multipart/form-data` with field `file`

**Response**:
```json
{
  "id": 1,
  "filename": "photo.jpg",
  "timestamp": "2024-01-15T10:30:00Z",
  "quality_score": 72,
  "quality_label": "DEGRADED",
  "issues": [
    { "type": "blur", "severity": "MEDIUM", "confidence": 0.61 },
    { "type": "noise", "severity": "LOW",   "confidence": 0.23 }
  ],
  "model_probabilities": {
    "ACCEPTABLE": 0.05, "DEGRADED": 0.78, "DEFECTIVE": 0.17
  }
}
```

**Quality labels**: `ACCEPTABLE` | `DEGRADED` | `DEFECTIVE`  
**Issue severities**: `LOW` | `MEDIUM` | `HIGH`

### `GET /analyses?page=1&page_size=20`

Paginated history of all analyses.

### `GET /analyses/{id}`

Single analysis by ID (includes raw features).

### `GET /health`

```json
{ "status": "ok" }
```

---

## How Inference Works

```
Image upload
    │
    ▼
feature_extraction.py
  • Decode with OpenCV (corruption check)
  • Laplacian variance  → blur score
  • HSV V-channel histogram → exposure ratios
  • High-freq energy   → noise score
  • Shannon entropy    → corruption check
    │
    ▼
inference.py
  • features_to_vector() → 7-dim float array
  • model.predict()      → class label (0/1/2)
  • model.predict_proba()→ per-class probabilities
  • Rule-based thresholds→ per-issue confidence
  • Composite quality score (0–100)
    │
    ▼
FastAPI response JSON + SQLite persistence
```

---

## Project Structure

```
smartcitylivinglab/
├── backend/
│   ├── feature_extraction.py   # CV feature engineering
│   ├── train_model.py          # synthetic data gen + RF training
│   ├── inference.py            # model load + prediction pipeline
│   ├── models.py               # SQLAlchemy + DB init
│   ├── main.py                 # FastAPI app
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.js / App.css
│   │   ├── api.js
│   │   └── components/
│   │       ├── UploadPage.js
│   │       ├── ResultCard.js
│   │       ├── HistoryPage.js
│   │       └── DetailPage.js
│   ├── public/index.html
│   ├── nginx.conf
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```
