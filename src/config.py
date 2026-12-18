from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SCORER_DIR = PROJECT_ROOT / "scorer_results"

TRAIN_FILE = DATA_DIR / "train_test.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEMPLATE_FILE = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_INPUT_FILE = DATA_DIR / "december_chart_inputs.csv"

ROOT_PREDICTIONS_FILE = PROJECT_ROOT / "validation_predictions.csv"
OUTPUT_PREDICTIONS_FILE = OUTPUTS_DIR / "validation_predictions.csv"
OUTPUT_DECEMBER_FILE = OUTPUTS_DIR / "december_predictions.csv"

MODEL_ARTIFACT_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

TARGET_COL = "posted_rate"
ID_COL = "load_id"
DATE_COL = "date"
EQUIPMENT_CATEGORIES = ("Dry Van", "Reefer", "Flatbed")

# Clean RPM bounds used solely to shield Stage-1 linear trend estimation from
# corrupted 0.2x / 5x rate spikes (~1.4% of development loads).
CLEAN_RPM_MIN = 1.0
CLEAN_RPM_MAX = 4.0

# 3-fold expanding-window chronological CV splits (all strictly within Jan-Oct 2025)
CHRONOLOGICAL_FOLDS = [
    ("Fold 1 (Jul-Aug)", "2025-07-01", "2025-09-01"),
    ("Fold 2 (Aug-Sep)", "2025-08-01", "2025-10-01"),
    ("Fold 3 (Sep-Oct)", "2025-09-01", "2025-11-01"),
]
PRIMARY_OOT_FOLD = "Fold 3 (Sep-Oct)"

RANDOM_STATE = 42
