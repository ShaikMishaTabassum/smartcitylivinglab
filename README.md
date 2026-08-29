# AI-Powered Image Quality & Defect Detection

## Status
This submission was completed under significant time constraints. Core architecture, API contracts, and analysis approach are defined below; implementation is partial as noted per section. See "What's Implemented" vs "Planned" at the bottom.

## Problem
Full-stack application that accepts an image, evaluates visual quality, and flags issues (blur, under/overexposure, noise, corruption, potential defects) using CV + ML — no external AI APIs.

## Architecture
- **Backend**: FastAPI (Python) — REST API, image validation, analysis orchestration
- **AI/CV**: Classical feature extraction (Laplacian variance for blur, histogram-based exposure, noise estimation via wavelet/std-dev) feeding a lightweight scikit-learn classifier (RandomForest/GradientBoosting) mapping features → quality label
- **Database**: SQLite (via SQLAlchemy) — persists analysis results
- **Frontend**: React — upload UI, results display, history view
- **Deployment**: Docker Compose (backend + frontend services)

## Analysis Approach
Engineered features per image:
| Feature | Method | Detects |
|---|---|---|
| Sharpness | Laplacian variance | Blur |
| Brightness | Mean pixel intensity (HSV V-channel) | Under/overexposure |
| Contrast | Std dev of grayscale histogram | Flat/washed images |
| Noise | High-frequency energy (wavelet decomposition) | Sensor/compression noise |
| Corruption | File integrity + entropy check | Severe degradation |

These features feed a classifier trained on synthetically degraded images (clean source images with programmatically applied blur/noise/exposure shifts at varying severities), since no labeled defect dataset was available in the time given.

## API

`POST /analyze` — multipart image upload
```json
{
  "quality_score": 82,
  "quality_label": "ACCEPTABLE",
  "issues": [{"type": "noise", "severity": "low", "confidence": 0.71}]
}
```

`GET /analyses` — list past results
`GET /analyses/{id}` — single result
`GET /health` — service status

## Setup
```bash
git clone <repo-url>
cd <repo>
docker-compose up --build
# backend: http://localhost:8000
# frontend: http://localhost:3000
```

## Evaluation
Planned: hold-out set of synthetically degraded images, evaluated via accuracy/F1 per issue type and confusion matrix across quality labels (ACCEPTABLE/DEGRADED/DEFECTIVE).

## Explainability
Per-issue confidence scores are returned directly from the classifier's predict_proba output, paired with the raw feature values (e.g. sharpness score, brightness delta) that triggered the flag — giving a human-readable reason per detection.

## Limitations / What's Implemented vs Planned
- [ ] Feature extraction module — *(mark done items as you complete them)*
- [ ] Classifier training pipeline
- [ ] FastAPI endpoints
- [ ] SQLite persistence
- [ ] React frontend
- [ ] Docker Compose
- [ ] Evaluation metrics + confusion matrix

Given more time, priorities would be: complete the classical-feature pipeline first (highest reliability-to-effort ratio), then wire up the API contract, then frontend.
