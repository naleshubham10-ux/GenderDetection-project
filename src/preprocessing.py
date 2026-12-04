"""
Image preprocessing pipeline (Project Goal 1).

Steps applied to every image
----------------------------
1. Safe read      - cv2.imdecode handles non-ASCII paths and skips corrupt files.
2. Face detection - OpenCV Haar cascade finds the largest face in the frame.
                    If no face is found (already-cropped faces, side views) we
                    fall back to a centre square crop so no image is lost.
3. Crop + margin  - 20 % margin keeps hairline / jaw, which carry gender cues.
4. Grayscale      - removes colour bias (lighting, make-up colour, background).
5. CLAHE          - contrast-limited histogram equalisation normalises lighting.
6. Resize         - fixed 64x64 for classical ML, 128x128 RGB for the CNN.
7. Scale          - pixel values to [0, 1].
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from config import FACE_MARGIN, FACE_SIZE, MIN_FACE_PX, MODELS_DIR

_CASCADE_PATHS = [MODELS_DIR / "haarcascade_frontalface_default.xml"]  # shipped with project
if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
    _CASCADE_PATHS.append(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
_cascade = None
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def get_face_cascade() -> cv2.CascadeClassifier:
    global _cascade
    if _cascade is None:
        for p in _CASCADE_PATHS:
            if p.is_file():
                c = cv2.CascadeClassifier(str(p))
                if not c.empty():
                    _cascade = c
                    break
        if _cascade is None:
            raise FileNotFoundError("haarcascade_frontalface_default.xml not found in models/")
    return _cascade


def read_image(path: str | Path) -> np.ndarray | None:
    """Read an image as BGR uint8; returns None if the file is corrupt/unreadable."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None
    if img is None or img.size == 0:
        return None
    return img


def file_md5(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def detect_faces(img_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return face boxes (x, y, w, h), largest first."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = get_face_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(MIN_FACE_PX, MIN_FACE_PX)
    )
    boxes = [tuple(int(v) for v in f) for f in faces]
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)


def crop_with_margin(img: np.ndarray, box, margin: float = FACE_MARGIN) -> np.ndarray:
    x, y, w, h = box
    H, W = img.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(W, x + w + mx), min(H, y + h + my)
    return img[y1:y2, x1:x2]


def center_square(img: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    s = min(H, W)
    y0, x0 = (H - s) // 2, (W - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def extract_face(img_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return (face_crop_bgr, face_was_detected)."""
    H, W = img_bgr.shape[:2]
    # very small images are almost always pre-cropped faces -> skip detection
    if min(H, W) >= 2 * MIN_FACE_PX:
        boxes = detect_faces(img_bgr)
        if boxes:
            return crop_with_margin(img_bgr, boxes[0]), True
    return center_square(img_bgr), False


def to_gray_face(face_bgr: np.ndarray, size: int = FACE_SIZE) -> np.ndarray:
    """Grayscale + CLAHE + resize -> float32 [0,1] array of shape (size, size)."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = _clahe.apply(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32) / 255.0


def to_rgb_face(face_bgr: np.ndarray, size: int) -> np.ndarray:
    """RGB resize for the CNN -> uint8 array (size, size, 3)."""
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def preprocess_path(path, size: int = FACE_SIZE):
    """Full pipeline for one file. Returns (gray_face, detected) or (None, False)."""
    img = read_image(path)
    if img is None:
        return None, False
    face, detected = extract_face(img)
    return to_gray_face(face, size), detected
