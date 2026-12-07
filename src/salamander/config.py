"""Paths and constants shared by the package, scripts and tests."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
EXPORT_DIR = MODELS_DIR / "export"          # what the app loads (NumPy/CSV/JSON, no scikit-learn)
BUNDLE_PATH = MODELS_DIR / "binary_plus_combined_matcher.joblib"   # written by the notebook
MODEL_CARD = REPO_ROOT / "docs" / "model_card.md"

RAW_CAPTURES = DATA_RAW / "salamander_captures_2020-2025.csv"
CAPTURES = DATA_PROCESSED / "captures.csv"   # cleaned capture history (one row per capture)
PROFILES = DATA_PROCESSED / "profiles.csv"   # one row per animal (candidate pool for the pair model)

# Columns whose site/sex reference distribution feeds the z-score / percentile features.
REF_COLS = ["Weight", "SVL", "Total Length", "Tail Length", "cond"]
# Total Length above this is a data-entry error in the raw CSV (the notebook blanks it, then rebuilds SVL + Tail).
TOTAL_LENGTH_MAX = 30

# --- Photo (ResNet18) matcher -------------------------------------------------
# Raw photo archive the user drops into data/raw/ ("Salamander Photos/<year>/IMG_xxxx.JPG").
PHOTO_ARCHIVE_GLOB = "*Salamander Photos*.zip"
# Per-image ResNet18 embeddings + their Salamander IDs (built by scripts/build_gallery.py).
PHOTO_GALLERY = EXPORT_DIR / "photo_gallery.npz"
# One cleaned, down-sized reference image per animal, shown in the UI.
GALLERY_IMAGES = DATA_PROCESSED / "gallery_images"
PHOTO_MANIFEST = DATA_PROCESSED / "photo_manifest.csv"
# ResNet18 penultimate-layer width.
EMBED_DIM = 512
IMAGE_SIZE = 224
# Weight on the photo signal when fusing with the pair model to RE-RANK candidates
# (0 = trees only, 1 = photo only). Default 0: on the current uncropped photos the raw ResNet18
# embedding is dominated by background and does not discriminate individuals (held-out top-1 ~ 0;
# see docs/model_card.md), so fusing would hurt. Raise it once a cropping / fine-tuned embedder makes
# the photo signal discriminative. scripts/build_gallery.py --eval re-measures the right value.
PHOTO_FUSION_WEIGHT = 0.0
# Reference-only cosine for flagging a "notably similar" candidate photo in the UI. NOT a verdict input:
# on this data wrong animals routinely exceed it, so the photo never overrides the recapture decision.
PHOTO_MATCH_THRESHOLD = 0.90
