"""
Feature extraction for image quality & defect detection.
Extracts engineered features from images using OpenCV + numpy.
No external APIs required.
"""

import cv2
import numpy as np
from scipy.stats import entropy as scipy_entropy
from typing import Dict, Any


def compute_laplacian_variance(gray: np.ndarray) -> float:
    """Blur detection: higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness_stats(hsv: np.ndarray) -> Dict[str, float]:
    """Under/overexposure: analyze V channel histogram."""
    v_channel = hsv[:, :, 2]
    total_pixels = v_channel.size
    dark_ratio = float(np.sum(v_channel < 50) / total_pixels)
    bright_ratio = float(np.sum(v_channel > 200) / total_pixels)
    mean_brightness = float(np.mean(v_channel))
    return {
        "dark_ratio": dark_ratio,
        "bright_ratio": bright_ratio,
        "mean_brightness": mean_brightness,
    }


def compute_noise_energy(gray: np.ndarray) -> float:
    """Noise detection: high-frequency energy via Laplacian minus blur response."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    diff = gray.astype(np.float32) - blurred.astype(np.float32)
    return float(np.mean(diff ** 2))


def compute_entropy(gray: np.ndarray) -> float:
    """Image entropy — very low entropy signals corruption/degradation."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-10)
    return float(scipy_entropy(hist + 1e-10))


def extract_features(image_bytes: bytes) -> Dict[str, Any]:
    """
    Decode image bytes and extract all quality features.
    Returns a dict of raw feature values plus a 'corrupted' flag.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {
            "corrupted": True,
            "laplacian_variance": 0.0,
            "dark_ratio": 0.0,
            "bright_ratio": 0.0,
            "mean_brightness": 0.0,
            "noise_energy": 0.0,
            "entropy": 0.0,
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = compute_brightness_stats(hsv)
    entropy_val = compute_entropy(gray)

    is_corrupted = bool(entropy_val < 0.5 and gray.size > 1000)

    return {
        "corrupted": is_corrupted,
        "laplacian_variance": compute_laplacian_variance(gray),
        "dark_ratio": brightness["dark_ratio"],
        "bright_ratio": brightness["bright_ratio"],
        "mean_brightness": brightness["mean_brightness"],
        "noise_energy": compute_noise_energy(gray),
        "entropy": entropy_val,
    }


def features_to_vector(features: Dict[str, Any]) -> np.ndarray:
    """Convert feature dict to ML input vector (order must match training)."""
    return np.array([
        float(features["laplacian_variance"]),
        float(features["dark_ratio"]),
        float(features["bright_ratio"]),
        float(features["mean_brightness"]),
        float(features["noise_energy"]),
        float(features["entropy"]),
        float(features["corrupted"]),
    ], dtype=np.float32)


FEATURE_NAMES = [
    "laplacian_variance",
    "dark_ratio",
    "bright_ratio",
    "mean_brightness",
    "noise_energy",
    "entropy",
    "corrupted",
]
