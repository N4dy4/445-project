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
