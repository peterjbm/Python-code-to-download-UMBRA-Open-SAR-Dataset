"""Shared constants for the SAR aircraft pipeline. See DESIGN.md."""
import os
from pathlib import Path

CHIP_SIZE = 128
IS_AIRCRAFT_CLASSES = ["non_aircraft", "aircraft"]
SIZE_CLASSES = ["small", "medium", "large"]
SIZE_BOUNDS_M = (20.0, 40.0)  # small < 20 m <= medium < 40 m <= large

WORK_DIR = Path(os.environ.get("SAR_AIRCRAFT_WORK", "work"))
SICD_DIR = WORK_DIR / "sicd"
CHIPS_DIR = WORK_DIR / "chips"
MANIFEST_PATH = CHIPS_DIR / "manifest.csv"
LABELS_PATH = CHIPS_DIR / "labels.csv"
MODELS_DIR = WORK_DIR / "models"
REPORTS_DIR = WORK_DIR / "reports"
