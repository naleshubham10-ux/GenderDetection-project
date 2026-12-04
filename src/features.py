"""
Hand-crafted feature extraction for classical ML.

* HOG  (Histogram of Oriented Gradients) - captures edge/shape structure:
         jawline, brow ridge, hair outline. Strongest single feature for gender.
* LBP  (Local Binary Patterns, 4x4 grid of uniform-LBP histograms) - captures
         skin texture (beard stubble, smoothness).
* Pixels (16x16 downsample) - coarse global appearance.

The three are concatenated into one vector per face.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

LBP_P, LBP_R, LBP_GRID = 8, 1, 4
N_LBP_BINS = LBP_P + 2  # uniform patterns


def hog_features(face: np.ndarray) -> np.ndarray:
    return hog(
        face, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
        block_norm="L2-Hys", feature_vector=True,
    ).astype(np.float32)


def lbp_features(face: np.ndarray) -> np.ndarray:
    img = (face * 255).astype(np.uint8)
    lbp = local_binary_pattern(img, LBP_P, LBP_R, method="uniform")
    h, w = lbp.shape
    ch, cw = h // LBP_GRID, w // LBP_GRID
    feats = []
    for i in range(LBP_GRID):
        for j in range(LBP_GRID):
            cell = lbp[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw]
            hist, _ = np.histogram(cell, bins=N_LBP_BINS, range=(0, N_LBP_BINS), density=True)
            feats.append(hist)
    return np.concatenate(feats).astype(np.float32)


def pixel_features(face: np.ndarray, size: int = 16) -> np.ndarray:
    return cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)


def extract_features(face: np.ndarray) -> np.ndarray:
    """face: float32 grayscale [0,1], shape (64, 64)."""
    return np.concatenate([hog_features(face), lbp_features(face), pixel_features(face)])


def extract_batch(faces: np.ndarray) -> np.ndarray:
    return np.vstack([extract_features(f) for f in faces])


def feature_blocks(face_size: int = 64) -> dict[str, int]:
    """Length of each feature block (useful for reporting)."""
    dummy = np.zeros((face_size, face_size), np.float32)
    return {
        "HOG": len(hog_features(dummy)),
        "LBP": len(lbp_features(dummy)),
        "Pixels": len(pixel_features(dummy)),
    }
