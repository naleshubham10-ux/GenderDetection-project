"""
Dataset discovery.

The DataMites zip contains folders of Male and Female images. The exact layout
can vary (e.g. `Dataset/Train/Male`, `Gender/male`, `Training/female` ...), so we
walk the whole `data/` tree and label every image by the nearest parent folder
whose name means male or female. If a parent folder is called test/validation,
the image is tagged as part of the given test split.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from config import DATA_DIR, IMG_EXTS

MALE_NAMES = {"male", "males", "man", "men", "m"}
FEMALE_NAMES = {"female", "females", "woman", "women", "f"}
TEST_NAMES = {"test", "testing", "val", "valid", "validation"}


def _label_from_parts(parts: list[str]) -> str | None:
    for p in reversed(parts):          # nearest folder wins
        p = p.lower().strip()
        if p in MALE_NAMES:
            return "male"
        if p in FEMALE_NAMES:
            return "female"
    return None


def scan_dataset(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Return a DataFrame with columns: path, label, split ('train'/'test'/'unspecified')."""
    data_dir = Path(data_dir)
    rows = []
    for root, dirs, files in os.walk(data_dir):
        dirs[:] = [d for d in dirs if not d.startswith((".", "_", "__MACOSX"))]
        rel_parts = Path(root).relative_to(data_dir).parts
        label = _label_from_parts(list(rel_parts))
        if label is None:
            continue
        lower = {p.lower() for p in rel_parts}
        if lower & TEST_NAMES:
            split = "test"
        elif lower & {"train", "training"}:
            split = "train"
        else:
            split = "unspecified"
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                rows.append({"path": str(Path(root) / f), "label": label, "split": split})

    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    if df.empty:
        raise FileNotFoundError(
            f"No Male/Female images found under {data_dir}. "
            "Extract PRAICP-1001-GenderDetc.zip into the data/ folder."
        )
    return df.sort_values("path").reset_index(drop=True)


if __name__ == "__main__":
    d = scan_dataset()
    print(d.groupby(["split", "label"]).size())
