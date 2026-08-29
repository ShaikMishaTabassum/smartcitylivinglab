"""
Synthetic training data generation + RandomForestClassifier training.
Run: python train_model.py
Produces: model.pkl in the same directory.
No external datasets — all images generated programmatically via PIL/numpy.
"""

import io
import os
import random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from feature_extraction import extract_features, features_to_vector

# Labels
LABEL_ACCEPTABLE = 0
LABEL_DEGRADED = 1
LABEL_DEFECTIVE = 2
LABEL_NAMES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]

random.seed(42)
np.random.seed(42)


# ─────────────────────────────────────────
# Synthetic clean image generators
# ─────────────────────────────────────────

def make_gradient_image(size=128):
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        arr[i, :, 0] = int(i * 255 / size)
        arr[:, i, 1] = int(i * 200 / size)
        arr[i, :, 2] = 128
    return Image.fromarray(arr)


def make_solid_image(size=128):
    color = (random.randint(60, 200), random.randint(60, 200), random.randint(60, 200))
    return Image.new("RGB", (size, size), color)


def make_checkerboard(size=128, square=16):
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for r in range(0, size, square):
        for c in range(0, size, square):
            val = 200 if ((r // square + c // square) % 2 == 0) else 50
            arr[r:r+square, c:c+square] = val
    return Image.fromarray(arr)


def make_circles(size=128):
    arr = np.full((size, size, 3), 128, dtype=np.uint8)
    import cv2
    for _ in range(6):
        cx, cy = random.randint(10, size-10), random.randint(10, size-10)
        r = random.randint(5, 30)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        cv2.circle(arr, (cx, cy), r, color, -1)
    return Image.fromarray(arr)


def make_noise_image(size=128):
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


BASE_GENERATORS = [
    make_gradient_image,
    make_solid_image,
    make_checkerboard,
    make_circles,
]


def pil_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# ─────────────────────────────────────────
# Degradation functions
# ─────────────────────────────────────────

def apply_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_noise(img: Image.Image, sigma: float) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_brightness(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(factor)


def apply_corruption(img: Image.Image) -> bytes:
    """Return truncated/garbage bytes to simulate corruption."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    data = buf.getvalue()
    # Truncate to first 30% of bytes — produces undecodable JPEG
    return data[:max(100, len(data) // 3)] + b"\x00" * 20


# ─────────────────────────────────────────
# Dataset generation
# ─────────────────────────────────────────

def generate_dataset(samples_per_class=120):
    X, y = [], []

    def add(image_bytes, label):
        features = extract_features(image_bytes)
        vec = features_to_vector(features)
        X.append(vec)
        y.append(label)

    # ── ACCEPTABLE: clean images, mild degradation ──
    for _ in range(samples_per_class):
        gen = random.choice(BASE_GENERATORS)
        img = gen(size=random.choice([64, 96, 128]))
        # Occasionally add very mild blur/noise
        if random.random() < 0.3:
            img = apply_blur(img, radius=random.uniform(0.3, 0.8))
        if random.random() < 0.3:
            img = apply_noise(img, sigma=random.uniform(1, 5))
        if random.random() < 0.3:
            img = apply_brightness(img, factor=random.uniform(0.85, 1.15))
        add(pil_to_bytes(img), LABEL_ACCEPTABLE)

    # ── DEGRADED: moderate blur / noise / exposure issues ──
    for _ in range(samples_per_class):
        gen = random.choice(BASE_GENERATORS)
        img = gen(size=random.choice([64, 96, 128]))
        degradation = random.choice(["blur", "noise", "underexpose", "overexpose"])
        if degradation == "blur":
            img = apply_blur(img, radius=random.uniform(2, 5))
        elif degradation == "noise":
            img = apply_noise(img, sigma=random.uniform(20, 50))
        elif degradation == "underexpose":
            img = apply_brightness(img, factor=random.uniform(0.1, 0.35))
        elif degradation == "overexpose":
            img = apply_brightness(img, factor=random.uniform(2.5, 4.0))
        add(pil_to_bytes(img), LABEL_DEGRADED)

    # ── DEFECTIVE: severe degradation or corruption ──
    for _ in range(samples_per_class):
        gen = random.choice(BASE_GENERATORS)
        img = gen(size=random.choice([64, 96, 128]))
        degradation = random.choice(["heavy_blur", "heavy_noise", "corrupt", "extreme_exposure"])
        if degradation == "heavy_blur":
            img = apply_blur(img, radius=random.uniform(8, 20))
            add(pil_to_bytes(img), LABEL_DEFECTIVE)
        elif degradation == "heavy_noise":
            img = apply_noise(img, sigma=random.uniform(70, 120))
            add(pil_to_bytes(img), LABEL_DEFECTIVE)
        elif degradation == "corrupt":
            corrupt_bytes = apply_corruption(img)
            add(corrupt_bytes, LABEL_DEFECTIVE)
        elif degradation == "extreme_exposure":
            factor = random.choice([random.uniform(0.02, 0.08), random.uniform(6.0, 10.0)])
            img = apply_brightness(img, factor=factor)
            add(pil_to_bytes(img), LABEL_DEFECTIVE)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ─────────────────────────────────────────
# Train & save
# ─────────────────────────────────────────

def train():
    print("Generating synthetic training data...")
    X, y = generate_dataset(samples_per_class=150)
    print(f"Dataset: {X.shape[0]} samples, class distribution: "
          f"{dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    joblib.dump(clf, model_path)
    print(f"\nModel saved to {model_path}")
    return clf


if __name__ == "__main__":
    train()
