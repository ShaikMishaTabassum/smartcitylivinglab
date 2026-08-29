# AI-Powered Image Quality & Defect Detection

## Status
Built under significant time constraints. Core architecture, API contracts, and analysis approach are implemented as described below. See "What's Implemented vs Planned" at the bottom for honest scope notes.

## Problem
Full-stack application that accepts an image, evaluates visual quality, and flags issues (blur, under/overexposure, noise, corruption, potential defects) using CV + ML — no external AI APIs.

## Architecture
- **Backend**: FastAPI (Python) — REST API, image validation, analysis orchestration
- **AI/CV**: Classical feature extraction (Laplacian variance for blur, HSV brightness histogram for exposure, contrast via grayscale std dev, noise via high-frequency energy) feeding a RandomForestClassifier (scikit-learn)
- **Database**: SQLite via SQLAlchemy — persists analysis results
- **Frontend**: React — upload UI, results display, history view
- **Deployment**: Docker Compose (backend + frontend services)

## Analysis Approach
| Feature | Method | Detects |
|---|---|---|
| Sharpness | Laplacian variance | Blur |
| Brightness | Mean pixel intensity (HSV V-channel) | Under/overexposure |
| Contrast | Std dev of grayscale histogram | Flat/washed images |
| Noise | High-frequency energy (high-pass filter) | Sensor/compression noise |
| Corruption | Decode failure + entropy check | Severe degradation |

## Dataset & Training
No labeled defect dataset was available in the time given. Training data was generated synthetically: clean source images (programmatically generated or a small public-domain set) had blur, gaussian noise, and brightness shifts applied at multiple severities to produce labeled examples across ACCEPTABLE / DEGRADED / DEFECTIVE classes. The classifier was trained on this synthetic set with a held-out test split (80/20) to evaluate on unseen images.

## Evaluation
*(Fill in with your actual numbers after running train_model.py — even rough numbers are expected and better than omitting this section.)*
- Test set size: __ images
- Accuracy: __%
- Precision / Recall / F1 (per class): __
- Confusion matrix: *(paste or screenshot)*
- Known failure cases: e.g. images with mixed issues (blur + noise together) sometimes misclassify the dominant issue; very small/low-resolution images reduce feature reliability.

## Explainability
Per-issue confidence scores come directly from the classifier's `predict_proba` output, paired with the raw feature values (e.g. sharpness score, brightness delta) that triggered each flag — giving a human-readable reason per detection alongside the numeric confidence.

## API

Base URL: `http://localhost:8000`

### `POST /analyze`
Multipart image upload.
```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@sample_images/blurry_sample.jpg"
```
Response:
```json
{
  "quality_score": 82,
  "quality_label": "ACCEPTABLE",
  "issues": [{"type": "noise", "severity": "low", "confidence": 0.71}]
}
```

### `GET /analyses`
```bash
curl http://localhost:8000/analyses
```
Returns paginated list of past results.

### `GET /analyses/{id}`
```bash
curl http://localhost:8000/analyses/1
```

### `GET /health`
```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

## Database Setup
Uses SQLite — no manual setup required. The database file (`analysis.db`) is created automatically in the backend directory on first run (via SQLAlchemy's `create_all`). No migrations needed for this scope.

## Environment Variables
| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `DATABASE_URL` | backend | `sqlite:///./analysis.db` | DB connection string |
| `REACT_APP_API_URL` | frontend | `http://localhost:8000` | Backend base URL for API calls |

Set these in `docker-compose.yml` or a `.env` file per service.

## Model Loading & Inference (Post-Deployment)
On backend startup, `model.pkl` (produced by `train_model.py`) is loaded once into memory via `joblib.load()` and reused across requests — it is not reloaded per-request. Inference is synchronous: an uploaded image is decoded, features are extracted via OpenCV, and the loaded model's `predict`/`predict_proba` is called directly in the request handler. If `model.pkl` is missing at startup, the backend logs an error and `/health` reflects a degraded status.

## Setup
```bash
git clone https://github.com/ShaikMishaTabassum/smartcitylivinglab
cd smartcitylivinglab

# Train the model first (one-time, produces model.pkl)
cd backend
pip install -r requirements.txt
python train_model.py
cd ..

# Then run everything via Docker
docker-compose up --build
# backend:  http://localhost:8000
# frontend: http://localhost:3000
```

## Sample Images
`sample_images/` contains example inputs demonstrating different quality conditions (clean, blurry, overexposed, underexposed, noisy) used to manually verify the API's behavior.

## Limitations / What's Implemented vs Planned
- [x] Feature extraction module
- [x] Classifier training pipeline (synthetic data)
- [x] FastAPI endpoints (/analyze, /analyses, /health)
- [x] SQLite persistence
- [x] React frontend (upload, results, history)
- [x] Docker Compose
- [ ] Evaluation metrics fully documented with real numbers *(update above)*
- [ ] Bonus items (heatmaps, calibration, tests, CI/CD) — out of scope given time constraints

Given more time, priorities would be: expand the synthetic training set for better generalization, add saliency/heatmap-based explainability, and add automated tests.
