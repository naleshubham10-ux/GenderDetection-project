"""
Builds the processed dataset once and caches it to data/_cache/processed.npz.

Cleaning done here:
  * unreadable / corrupt images dropped
  * exact duplicate files (same MD5) dropped - avoids train/test leakage
  * records whether a face was detected, for the preprocessing report
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import CACHE_DIR, CLASSES, CNN_SIZE, DATA_DIR, FACE_SIZE
from data_loader import scan_dataset
from preprocessing import extract_face, file_md5, read_image, to_gray_face, to_rgb_face

CACHE_FILE = CACHE_DIR / "processed.npz"


def build_dataset(data_dir=DATA_DIR, use_cache: bool = True, verbose: bool = True) -> dict:
    if use_cache and CACHE_FILE.exists():
        d = np.load(CACHE_FILE, allow_pickle=True)
        out = {k: d[k] for k in d.files}
        out["log"] = out["log"].item()
        if verbose:
            print(f"Loaded cached dataset: {len(out['y'])} images from {CACHE_FILE.name}")
        return out

    df = scan_dataset(data_dir)
    n_found = len(df)
    df["md5"] = [file_md5(p) for p in df["path"]]
    n_dupes = int(df.duplicated("md5").sum())
    df = df.drop_duplicates("md5").reset_index(drop=True)

    gray, rgb, keep, detected, shapes = [], [], [], [], []
    for i, p in enumerate(df["path"]):
        img = read_image(p)
        if img is None:
            continue
        shapes.append(img.shape[:2])
        face, det = extract_face(img)
        gray.append(to_gray_face(face, FACE_SIZE))
        rgb.append(to_rgb_face(face, CNN_SIZE))
        detected.append(det)
        keep.append(i)
        if verbose and (i + 1) % 500 == 0:
            print(f"  processed {i + 1}/{len(df)}")

    df = df.iloc[keep].reset_index(drop=True)
    log = {
        "images_found": n_found,
        "duplicates_removed": n_dupes,
        "corrupt_removed": n_found - n_dupes - len(df),
        "final_images": len(df),
        "faces_detected": int(np.sum(detected)),
        "fallback_centre_crop": int(len(detected) - np.sum(detected)),
    }
    out = {
        "X_gray": np.stack(gray).astype(np.float32),
        "X_rgb": np.stack(rgb).astype(np.uint8),
        "y": df["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int64),
        "split": df["split"].to_numpy(),
        "paths": df["path"].to_numpy(),
        "detected": np.array(detected, bool),
        "orig_shape": np.array(shapes, np.int32),
        "log": log,
    }
    np.savez_compressed(CACHE_FILE, **out)
    if verbose:
        print("Preprocessing summary:", log)
    return out


def train_test_indices(data: dict, test_size: float, seed: int):
    """Use the dataset's own test folder if present, else a stratified split."""
    from sklearn.model_selection import train_test_split

    split = data["split"]
    idx = np.arange(len(data["y"]))
    if (split == "test").any() and (split != "test").any():
        return idx[split != "test"], idx[split == "test"], "given"
    tr, te = train_test_split(idx, test_size=test_size, stratify=data["y"], random_state=seed)
    return tr, te, "stratified"


if __name__ == "__main__":
    d = build_dataset(use_cache=False)
    print(pd.Series(d["y"]).map(dict(enumerate(CLASSES))).value_counts())
