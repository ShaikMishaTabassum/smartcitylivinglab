"""
Model inference: load model.pkl, run predictions, map to API response format.
"""

import os
import joblib
import numpy as np
from typing import Dict, Any, List

from feature_extraction import extract_features, features_to_vector, FEATURE_NAMES

LABEL_NAMES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]

# Issue type mapping: which feature dimensions flag which issue
ISSUE_DETECTORS = [
    # (issue_type, feature_index, high_is_bad, degraded_thresh, defective_thresh)
    ("blur",          0, False, 80.0,   20.0),   # laplacian_variance: low = blurry
    ("underexposure", 1, True,  0.40,   0.70),   # dark_ratio: high = dark
    ("overexposure",  2, True,  0.40,   0.70),   # bright_ratio: high = bright
    ("noise",         4, True,  15.0,   40.0),   # noise_energy: high = noisy
    ("corruption",    6, True,  0.5,    0.5),    # corrupted flag
]

_model = None


def load_model():
    global _model
    if _model is None:
        model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
        if not os.path.exists(model_path):
            raise RuntimeError(
                "model.pkl not found. Run: python train_model.py"
            )
        _model = joblib.load(model_path)
    return _model


def _severity_label(confidence: float) -> str:
    if confidence >= 0.75:
        return "HIGH"
    elif confidence >= 0.45:
        return "MEDIUM"
    return "LOW"


def _compute_quality_score(label: str, issues: List[Dict]) -> int:
    """
    Map label + issue severities to a 0-100 score.
    ACCEPTABLE baseline: 85-100, DEGRADED: 40-70, DEFECTIVE: 0-35
    """
    if label == "ACCEPTABLE":
        base = 90
    elif label == "DEGRADED":
        base = 55
    else:
        base = 20

    # Deduct for high-confidence issues
    deduction = sum(
        int(issue["confidence"] * 15)
        for issue in issues
        if issue["severity"] in ("HIGH", "MEDIUM")
    )
    return max(0, min(100, base - deduction))


def run_inference(image_bytes: bytes) -> Dict[str, Any]:
    """
    Full pipeline: extract features → model prediction → build response dict.
    """
    features = extract_features(image_bytes)
    vec = features_to_vector(features).reshape(1, -1)

    model = load_model()
    pred_label_idx = int(model.predict(vec)[0])
    pred_proba = model.predict_proba(vec)[0]  # shape: (3,)

    quality_label = LABEL_NAMES[pred_label_idx]

    # Build per-issue list using rule-based thresholds backed by model confidence
    issues = []

    # Blur
    lap_var = features["laplacian_variance"]
    if lap_var < 50.0:
        conf = float(np.clip((50.0 - lap_var) / 50.0, 0.0, 1.0))
        if conf > 0.15:
            issues.append({
                "type": "blur",
                "severity": _severity_label(conf),
                "confidence": round(conf, 3),
            })

    # Underexposure
    dark = features["dark_ratio"]
    if dark > 0.35:
        conf = float(np.clip((dark - 0.35) / 0.65, 0.0, 1.0))
        issues.append({
            "type": "underexposure",
            "severity": _severity_label(conf),
            "confidence": round(conf, 3),
        })

    # Overexposure
    bright = features["bright_ratio"]
    if bright > 0.55:
        conf = float(np.clip((bright - 0.55) / 0.45, 0.0, 1.0))
        issues.append({
            "type": "overexposure",
            "severity": _severity_label(conf),
            "confidence": round(conf, 3),
        })

    # Noise
    noise = features["noise_energy"]
    if noise > 25.0:
        conf = float(np.clip((noise - 25.0) / 80.0, 0.0, 1.0))
        issues.append({
            "type": "noise",
            "severity": _severity_label(conf),
            "confidence": round(conf, 3),
        })

    # Corruption
    if features["corrupted"]:
        issues.append({
            "type": "corruption",
            "severity": "HIGH",
            "confidence": 1.0,
        })

    # Low contrast (washed-out image)
    contrast = features.get("contrast", 999.0)
    if contrast < 20.0:
        conf = float(np.clip((20.0 - contrast) / 20.0, 0.0, 1.0))
        if conf > 0.2:
            issues.append({
                "type": "low_contrast",
                "severity": _severity_label(conf),
                "confidence": round(conf, 3),
            })

    # Low saturation (desaturated/faded)
    saturation = features.get("saturation", 999.0)
    if saturation < 15.0:
        conf = float(np.clip((15.0 - saturation) / 15.0, 0.0, 1.0))
        if conf > 0.2:
            issues.append({
                "type": "low_saturation",
                "severity": _severity_label(conf),
                "confidence": round(conf, 3),
            })

    quality_score = _compute_quality_score(quality_label, issues)

    return {
        "quality_score": quality_score,
        "quality_label": quality_label,
        "issues": issues,
        "raw_features": features,
        "model_probabilities": {
            LABEL_NAMES[i]: round(float(p), 4) for i, p in enumerate(pred_proba)
        },
    }
