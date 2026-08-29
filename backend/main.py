"""
FastAPI backend for image quality & defect detection.
Endpoints:
  POST /analyze          — upload image, get quality analysis
  GET  /analyses         — paginated history
  GET  /analyses/{id}    — single result
  GET  /health           — liveness check
"""

import json
import logging
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from models import Analysis, init_db, get_db
from inference import run_inference

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Image Quality & Defect Detection API", version="1.0.0")

# CORS — allow all origins for local dev; tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/png", "image/gif", "image/webp",
    "image/bmp", "image/tiff", "image/jpg",
}

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@app.on_event("startup")
async def startup():
    init_db()
    # Pre-load model at startup so first request isn't slow
    try:
        from inference import load_model
        load_model()
        logger.info("Model loaded successfully.")
    except RuntimeError as e:
        logger.warning(f"Model not loaded at startup: {e}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    # ── Validate content type ──
    ct = (file.content_type or "").lower()
    if ct not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{ct}'. Upload a JPEG, PNG, or similar image.",
        )

    # ── Read bytes ──
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")

    # ── Run inference ──
    try:
        result = run_inference(image_bytes)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail="Inference failed.")

    # ── Persist to DB ──
    record = Analysis(
        filename=file.filename or "unknown",
        quality_score=result["quality_score"],
        quality_label=result["quality_label"],
        issues_json=json.dumps(result["issues"]),
        features_json=json.dumps(result["raw_features"]),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id": record.id,
        "filename": record.filename,
        "timestamp": record.timestamp.isoformat() + "Z",
        "quality_score": result["quality_score"],
        "quality_label": result["quality_label"],
        "issues": result["issues"],
        "raw_features": result["raw_features"],
        "model_probabilities": result.get("model_probabilities", {}),
    }


@app.get("/analyses")
def list_analyses(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    offset = (page - 1) * page_size
    total = db.query(Analysis).count()
    records = (
        db.query(Analysis)
        .order_by(Analysis.timestamp.desc())
        .offset(offset)
        .limit(page_size)
        .all()
    )
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "results": [r.to_dict() for r in records],
    }


@app.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: int, db: Session = Depends(get_db)):
    record = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return record.to_dict()
