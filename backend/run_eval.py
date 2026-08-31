"""
Standalone evaluation script. Regenerates the exact same training/test split
used by train_model.py (same seed, same generators) and produces real metrics.
"""

import io, random, os
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score
)
from feature_extraction import extract_features, features_to_vector, FEATURE_NAMES

LABEL_NAMES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
random.seed(42)
np.random.seed(42)

# ── image generators (identical to train_model.py) ──
def make_gradient(size=128):
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        arr[i, :, 0] = int(i * 255 / size)
        arr[:, i, 1] = int(i * 200 / size)
        arr[i, :, 2] = 128
    return Image.fromarray(arr)

def make_solid(size=128):
    return Image.new("RGB", (size, size), (
        random.randint(60, 200), random.randint(60, 200), random.randint(60, 200)))

def make_checker(size=128, sq=16):
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for r in range(0, size, sq):
        for c in range(0, size, sq):
            arr[r:r+sq, c:c+sq] = 200 if (r//sq + c//sq) % 2 == 0 else 50
    return Image.fromarray(arr)

def make_circles(size=128):
    import cv2
    arr = np.full((size, size, 3), 128, dtype=np.uint8)
    for _ in range(6):
        cx, cy = random.randint(10, size-10), random.randint(10, size-10)
        r = random.randint(5, 30)
        color = (random.randint(0,255), random.randint(0,255), random.randint(0,255))
        cv2.circle(arr, (cx, cy), r, color, -1)
    return Image.fromarray(arr)

GENS = [make_gradient, make_solid, make_checker, make_circles]

def pil2bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()

def apply_blur(img, radius):
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def apply_noise(img, sigma):
    arr = np.array(img).astype(np.float32)
    arr = np.clip(arr + np.random.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def apply_brightness(img, factor):
    return ImageEnhance.Brightness(img).enhance(factor)

def apply_corruption(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    data = buf.getvalue()
    return data[:max(100, len(data) // 3)] + b"\x00" * 20

# ── build dataset (same as train_model.py) ──
X, y, meta = [], [], []

# ACCEPTABLE
for _ in range(150):
    img = random.choice(GENS)(size=random.choice([64, 96, 128]))
    if random.random() < 0.3: img = apply_blur(img, random.uniform(0.3, 0.8))
    if random.random() < 0.3: img = apply_noise(img, random.uniform(1, 5))
    if random.random() < 0.3: img = apply_brightness(img, random.uniform(0.85, 1.15))
    f = extract_features(pil2bytes(img))
    X.append(features_to_vector(f)); y.append(0)
    meta.append({"label": 0, "deg": "clean"})

# DEGRADED
for _ in range(150):
    img = random.choice(GENS)(size=random.choice([64, 96, 128]))
    deg = random.choice(["blur", "noise", "underexpose", "overexpose"])
    if deg == "blur":        img = apply_blur(img, random.uniform(2, 5))
    elif deg == "noise":     img = apply_noise(img, random.uniform(20, 50))
    elif deg == "underexpose": img = apply_brightness(img, random.uniform(0.1, 0.35))
    elif deg == "overexpose":  img = apply_brightness(img, random.uniform(2.5, 4.0))
    f = extract_features(pil2bytes(img))
    X.append(features_to_vector(f)); y.append(1)
    meta.append({"label": 1, "deg": deg})

# DEFECTIVE
for _ in range(150):
    img = random.choice(GENS)(size=random.choice([64, 96, 128]))
    deg = random.choice(["heavy_blur", "heavy_noise", "corrupt", "extreme_exposure"])
    if deg == "heavy_blur":
        bimg = apply_blur(img, random.uniform(8, 20)); b = pil2bytes(bimg)
    elif deg == "heavy_noise":
        bimg = apply_noise(img, random.uniform(70, 120)); b = pil2bytes(bimg)
    elif deg == "corrupt":
        b = apply_corruption(img)
    elif deg == "extreme_exposure":
        factor = random.choice([random.uniform(0.02, 0.08), random.uniform(6.0, 10.0)])
        bimg = apply_brightness(img, factor); b = pil2bytes(bimg)
    f = extract_features(b)
    X.append(features_to_vector(f)); y.append(2)
    meta.append({"label": 2, "deg": deg})

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

# ── same split as train_model.py ──
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(sss.split(X, y))
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
meta_test = [meta[i] for i in test_idx]

# ── train (identical hyperparams) ──
clf = RandomForestClassifier(
    n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)

print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
report = classification_report(y_test, y_pred, target_names=LABEL_NAMES)
print(report)

cm = confusion_matrix(y_test, y_pred)
print("=" * 60)
print("CONFUSION MATRIX  (rows=true, cols=predicted)")
print("Classes: ACCEPTABLE, DEGRADED, DEFECTIVE")
print("=" * 60)
print(cm)
print()

roc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
print(f"ROC-AUC (macro OvR): {roc:.4f}")
print()

# ── misclassified examples ──
print("=" * 60)
print("MISCLASSIFIED EXAMPLES")
print("=" * 60)
wrong = [(i, int(y_test[i]), int(y_pred[i]), meta_test[i], X_test[i])
         for i in range(len(y_test)) if y_test[i] != y_pred[i]]
for rank, (idx2, true, pred, m, fvec) in enumerate(wrong[:8]):
    print(f"\nExample {rank+1}:")
    print(f"  True={LABEL_NAMES[true]}  Predicted={LABEL_NAMES[pred]}  Degradation={m['deg']}")
    for fname, val in zip(FEATURE_NAMES, fvec):
        print(f"    {fname:<22} = {val:.4f}")
