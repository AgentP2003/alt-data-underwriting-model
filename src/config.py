"""Paths and shared constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
OUTPUTS_PLOTS = ROOT / "outputs" / "plots"
OUTPUTS_TABLES = ROOT / "outputs" / "tables"

TARGET_COL = "TARGET"
ID_COL = "SK_ID_CURR"

RANDOM_STATE = 42
