# Image Quality & Defect Detection App

AI-powered image quality analysis using classical computer vision (OpenCV) + a locally-trained
RandomForest classifier. No external APIs, no API keys — runs entirely offline.

---

## Quick Start (Docker Compose)

```bash
git clone https://github.com/ShaikMishaTabassum/smartcitylivinglab
cd smartcitylivinglab
docker compose up --build
```

- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Docs (Swagger)**: http://localhost:8000/docs

The backend Dockerfile runs `python train_model.py` at build time — model is already trained
when the container starts. No manual training step needed.

---

## Local Development

### Backend

```bash
cd backend
pip install -r requirements.txt
python train_model.py          # trains model → saves model.pkl + evaluation_report.txt
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run start                  # runs on http://localhost:3000
```

### Database Setup

SQLite is used. The database file (`analyses.db`) is **created automatically** in the
`backend/` directory on first startup — no setup, no migrations required.
To reset: delete `backend/analyses.db` and restart the server.

---

## Architecture

| Layer | Technology |
|---|---|
| Backend API | FastAPI + Uvicorn (Python 3.11) |
| AI/ML | scikit-learn RandomForestClassifier on 9 engineered CV features |
| Feature extraction | OpenCV + scipy (no external AI APIs) |
| Database | SQLite via SQLAlchemy ORM |
| Frontend | React + Vite |
| Deployment | Docker Compose (backend:8000, frontend:3000) |

---

## Model & Training

### Why RandomForestClassifier?

RF was selected over alternatives (SVM, logistic regression, lightweight CNN) because:
- Handles mixed-scale features without normalization
- Built-in `feature_importances_` for explainability
- Sub-millisecond inference, no GPU needed
- Robust on small synthetic datasets with 450 samples

### Training Data (fully synthetic — no external dataset needed)

`train_model.py` generates all training data programmatically:

1. **Clean base images** (PIL/numpy): gradients, solid colors, checkerboards, circles
2. **Programmatic degradations** at multiple severities:

| Class | Degradation Applied |
|---|---|
| `ACCEPTABLE` | None, or mild blur (r < 1), mild noise (σ < 5), mild brightness (±15%) |
| `DEGRADED` | Moderate blur (r 2–5), noise (σ 20–50), under-exposure (×0.1–0.35), over-exposure (×2.5–4) |
| `DEFECTIVE` | Heavy blur (r 8–20), heavy noise (σ 70–120), extreme exposure (×<0.08 or ×>6), truncated JPEG (corruption) |

3. **450 total samples** (150 per class), **80/20 stratified split** → 360 train / 90 test, seed=42

### Features Extracted (9 total)

| Feature | Method | Detects |
|---|---|---|
| `laplacian_variance` | Variance of Laplacian filter response | Blur / sharpness |
| `dark_ratio` | Fraction of HSV V-channel pixels < 50 | Underexposure |
| `bright_ratio` | Fraction of HSV V-channel pixels > 200 | Overexposure |
| `mean_brightness` | Mean HSV V-channel value | Overall exposure |
| `contrast` | RMS contrast = std dev of grayscale pixel values | Low contrast / washed-out |
| `saturation` | Mean HSV S-channel value | Desaturation / fading |
| `noise_energy` | Mean squared high-frequency residual (vs Gaussian blur) | Sensor / compression noise |
| `entropy` | Shannon entropy of grayscale histogram | Corruption / uniformity |
| `corrupted` | Boolean: OpenCV decode failure OR entropy < 0.5 | File corruption |

---

## Evaluation Results

Evaluated on **90 held-out test samples** (never seen during training):

```
              precision    recall  f1-score   support

  ACCEPTABLE       0.96      0.87      0.91        30
    DEGRADED       0.85      0.93      0.89        30
   DEFECTIVE       0.90      0.90      0.90        30

    accuracy                           0.90        90
   macro avg       0.90      0.90      0.90        90
weighted avg       0.90      0.90      0.90        90
```

**Confusion Matrix** (rows = true label, cols = predicted):

```
                Pred: ACCEPTABLE  Pred: DEGRADED  Pred: DEFECTIVE
True: ACCEPTABLE        26               2               2
True: DEGRADED           1              28               1
True: DEFECTIVE          0               3              27
```

**ROC-AUC (macro one-vs-rest): 0.9883**

Full report: [`backend/evaluation_report.txt`](backend/evaluation_report.txt)

### Feature Importances

| Feature | Importance |
|---|---|
| mean_brightness | 0.2293 |
| laplacian_variance | 0.1660 |
| noise_energy | 0.1495 |
| saturation | 0.1341 |
| entropy | 0.1160 |
| contrast | 0.1158 |
| bright_ratio | 0.0496 |
| dark_ratio | 0.0323 |
| corrupted | 0.0074 |

### Limitations & Failure Cases

1. **Synthetic training data**: Trained on generated images; real-world photos may have different feature distributions, reducing accuracy on natural photographs.
2. **Solid-color images**: Near-zero Laplacian variance (e.g. blank canvas) is indistinguishable from blur — false-positive blur detection expected.
3. **White/bright documents**: Large white areas can trigger overexposure detector even for correctly-exposed document scans.
4. **Low-entropy images**: Very simple images may be flagged as corrupt due to low Shannon entropy even if the file is intact.
5. **JPEG compression artifacts**: Heavy JPEG compression elevates `noise_energy`, causing mild false-positive noise detections.
6. **No spatial localization**: Reports image-level labels only — cannot identify which region contains the defect (no saliency map / Grad-CAM).
7. **Balanced training vs. skewed production**: Trained on balanced 150/150/150 classes; real-world data has far more ACCEPTABLE images, so DEFECTIVE precision may degrade in production.

---

## Explainability

Each API response includes multiple layers of explanation:

- **`model_probabilities`**: per-class confidence from `predict_proba()` (e.g. `{"ACCEPTABLE": 0.05, "DEGRADED": 0.78, "DEFECTIVE": 0.17}`)
- **Per-issue `confidence`**: how far each feature value exceeds the detection threshold, normalized to [0, 1]
- **`raw_features`** in `/analyses/{id}`: all 9 extracted feature values for full transparency
- **Feature importances** (above): `mean_brightness` and `laplacian_variance` are the two strongest drivers

---

## API Reference

Base URL: `http://localhost:8000`

### `POST /analyze`

Upload an image for quality analysis.

**Request**: `multipart/form-data`, field name `file` (JPEG, PNG, WebP, BMP, GIF, TIFF; max 20 MB)

**Response**:
```json
{
  "id": 1,
  "filename": "photo.jpg",
  "timestamp": "2024-01-15T10:30:00Z",
  "quality_score": 72,
  "quality_label": "DEGRADED",
  "issues": [
    { "type": "blur",         "severity": "MEDIUM", "confidence": 0.61 },
    { "type": "noise",        "severity": "LOW",    "confidence": 0.23 },
    { "type": "low_contrast", "severity": "LOW",    "confidence": 0.18 }
  ],
  "raw_features": {
    "laplacian_variance": 12.4, "dark_ratio": 0.02, "bright_ratio": 0.11,
    "mean_brightness": 142.3, "contrast": 38.1, "saturation": 67.2,
    "noise_energy": 31.4, "entropy": 4.82, "corrupted": false
  },
  "model_probabilities": {
    "ACCEPTABLE": 0.05, "DEGRADED": 0.78, "DEFECTIVE": 0.17
  }
}
```

**Quality labels**: `ACCEPTABLE` | `DEGRADED` | `DEFECTIVE`

**Issue types**: `blur` | `underexposure` | `overexposure` | `noise` | `corruption` | `low_contrast` | `low_saturation`

**Severities**: `LOW` | `MEDIUM` | `HIGH`

**Error codes**:
- `422` — non-image content-type or empty file
- `413` — file exceeds 20 MB
- `503` — model not loaded
- `500` — inference error

### `GET /analyses?page=1&page_size=20`

Paginated list of all past analyses. Returns `total`, `page`, `page_size`, `results[]`.

### `GET /analyses/{id}`

Single analysis by ID. Includes `raw_features` and `issues`.

### `GET /health`

```json
{ "status": "ok" }
```

### Example curl requests

```bash
# Health check
curl http://localhost:8000/health

# Analyze a sample image
curl -X POST http://localhost:8000/analyze \
  -F "file=@sample_images/sample_blurry.jpg"

# Analyze with clean image
curl -X POST http://localhost:8000/analyze \
  -F "file=@sample_images/sample_clean.jpg"

# Get paginated history
curl "http://localhost:8000/analyses?page=1&page_size=10"

# Get single result by ID
curl http://localhost:8000/analyses/1
```

---

## How Inference Works (Post-Deployment)

```
Image bytes (multipart upload)
    │
    ▼
main.py — validate content-type, size; reject non-images
    │
    ▼
feature_extraction.py — extract 9 features:
  • OpenCV imdecode() → None = corrupted flag
  • cv2.Laplacian variance → sharpness
  • HSV V-channel histogram → dark_ratio, bright_ratio, mean_brightness
  • gray.std() → RMS contrast
  • HSV S-channel mean → saturation
  • (img - GaussianBlur) energy → noise_energy
  • scipy Shannon entropy → entropy
    │
    ▼
inference.py — RandomForest prediction:
  • features_to_vector() → float32[9]
  • model.predict() → class index {0=ACCEPTABLE, 1=DEGRADED, 2=DEFECTIVE}
  • model.predict_proba() → [p0, p1, p2]
  • Rule-based thresholds → per-issue type, severity, confidence
  • Quality score = base(label) − Σ deduction(issue severity)
    │
    ▼
SQLAlchemy → persist to analyses.db
    │
    ▼
JSON response (score, label, issues, raw_features, model_probabilities)
```

`model.pkl` (~1.4 MB) loaded once at startup via `joblib.load()` — cached in memory.
Inference latency: < 5 ms per image.

---

## Sample Images

The `sample_images/` directory contains 5 test images demonstrating different quality conditions:

| File | Condition | Expected Label |
|---|---|---|
| `sample_clean.jpg` | Sharp, well-exposed with texture | ACCEPTABLE |
| `sample_blurry.jpg` | Gaussian blur radius=10 | DEFECTIVE |
| `sample_underexposed.jpg` | Brightness factor=0.15 | DEGRADED/DEFECTIVE |
| `sample_overexposed.jpg` | Brightness factor=4.0 | DEGRADED/DEFECTIVE |
| `sample_noisy.jpg` | Gaussian noise σ=60 | DEGRADED |

```bash
# Test all samples
for f in sample_images/*.jpg; do
  echo "=== $f ==="; curl -s -X POST http://localhost:8000/analyze -F "file=@$f" | python3 -m json.tool
done
```

---

## Project Structure

```
smartcitylivinglab/
├── backend/
│   ├── feature_extraction.py    # 9 engineered CV features
│   ├── train_model.py           # synthetic data gen + RF training + eval report
│   ├── inference.py             # model load + prediction + per-issue confidence
│   ├── models.py                # SQLAlchemy ORM + SQLite init
│   ├── main.py                  # FastAPI app — 4 endpoints
│   ├── requirements.txt
│   ├── model.pkl                # trained RandomForest (1.4 MB, 90% test accuracy)
│   ├── evaluation_report.txt    # full metrics + confusion matrix + limitations
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.jsx / App.css
│   │   ├── api.js               # fetch wrappers, reads VITE_BACKEND_URL
│   │   └── components/
│   │       ├── UploadPage.jsx   # drag/drop, preview, analyze, loading state
│   │       ├── ResultCard.jsx   # score, label badge, issues, raw feature stats
│   │       ├── HistoryPage.jsx  # paginated history table
│   │       └── DetailPage.jsx   # single result + raw features
│   ├── index.html
│   ├── vite.config.js
│   ├── nginx.conf
│   └── Dockerfile
├── sample_images/               # 5 test images (clean, blurry, dark, bright, noisy)
├── docker-compose.yml
└── README.md
```

---

## Environment Variables

| Variable | Service | Default | Description |
|---|---|---|---|
| `VITE_BACKEND_URL` | Frontend (build arg) | `http://localhost:8000` | Backend API base URL baked into Vite production build |
| `DATABASE_URL` | Backend | `sqlite:///./analyses.db` | SQLAlchemy DB URL; Docker sets this to `sqlite:////app/data/analyses.db` so the DB lives in the persisted volume |
| `PYTHONUNBUFFERED` | Backend | `1` | Flush Python stdout/stderr immediately so logs appear in `docker logs` |

---

## Deployment Notes

- **docker-compose.yml** wires backend (port 8000) and frontend (port 3000/80)
- **Backend image**: builds and trains the model at Docker build time (`RUN python train_model.py`) — model is baked into the image, no runtime training needed
- **Frontend image**: Vite production build served via nginx — no Node.js at runtime
- **SQLite DB** is stored at `/app/data/analyses.db` inside the container, persisted via Docker named volume `backend_data` mounted at `/app/data`. The full `/app` directory is **not** volume-mounted so the built-in source files and `model.pkl` remain intact.
- **Frontend→backend networking**: The browser calls `http://localhost:8000` directly (host port). This works because Docker publishes the backend on host port 8000. No inter-container DNS needed for the API calls.
- No cloud deployment — local Docker Compose is the intended runtime
