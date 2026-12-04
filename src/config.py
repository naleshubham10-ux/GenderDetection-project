"""
Central configuration for PRAICP-1001 Gender Detection.
Every path and hyper-parameter lives here so scripts and the notebook stay in sync.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"            # put the extracted DataMites dataset here
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CACHE_DIR = ROOT_DIR / "data" / "_cache"  # processed arrays (re-created automatically)

for _d in (MODELS_DIR, FIGURES_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- labels
CLASSES = ["female", "male"]            # index 0 = female, 1 = male
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ---------------------------------------------------------------- preprocessing
FACE_SIZE = 64          # face crop size for classical ML (64x64 grayscale)
CNN_SIZE = 128          # input size for the CNN (128x128 RGB)
FACE_MARGIN = 0.20      # extra margin around detected face box
MIN_FACE_PX = 24        # ignore detections smaller than this

# ---------------------------------------------------------------- training
RANDOM_STATE = 42
TEST_SIZE = 0.20        # used only when the dataset has no separate test folder
CV_FOLDS = 5
PCA_VARIANCE = 0.95     # keep components explaining 95 % of variance

CNN_EPOCHS = 15
CNN_BATCH = 32
CNN_LR = 1e-3
