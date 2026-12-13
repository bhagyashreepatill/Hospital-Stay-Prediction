"""
Central configuration constants for the Hospital Length-of-Stay Prediction project.
"""

from pathlib import Path

# Base project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

DATASET_PATH = DATA_DIR / "synthetic_hospital_stay_data.csv"
LINEAR_MODEL_PATH = MODELS_DIR / "linear_regression_model.pkl"
TREE_MODEL_PATH = MODELS_DIR / "decision_tree_model.pkl"
COMPARISON_RESULTS_PATH = MODELS_DIR / "model_comparison_results.csv"
METADATA_PATH = MODELS_DIR / "training_metadata.json"

TARGET_COLUMN = "Length of Stay"

NUMERIC_FEATURES = [
    "Age",
    "Heart Rate",
    "Blood Pressure",
    "Body Temperature",
    "Oxygen Saturation",
]

CATEGORICAL_FEATURES = [
    "Admission Type",
    "Diagnosis Category",
]

FEATURE_COLUMNS = [
    "Age",
    "Admission Type",
    "Diagnosis Category",
    "Heart Rate",
    "Blood Pressure",
    "Body Temperature",
    "Oxygen Saturation",
]

ADMISSION_TYPES = ["Emergency", "Urgent", "Elective"]

DIAGNOSIS_CATEGORIES = [
    "Respiratory Infection",
    "Cardiac Condition",
    "Orthopedic Injury",
    "Gastrointestinal Disorder",
    "Neurological Disorder",
    "Diabetes Complications",
    "General Surgery",
    "Minor Observation",
]

# Input validation bounds (clinical sanity limits for form and backend validation)
FEATURE_LIMITS = {
    "Age": {"min": 1, "max": 110, "unit": "years", "default": 45},
    "Heart Rate": {"min": 35, "max": 200, "unit": "bpm", "default": 82},
    "Blood Pressure": {"min": 60, "max": 240, "unit": "mmHg (Systolic)", "default": 122},
    "Body Temperature": {"min": 94.0, "max": 107.0, "unit": "°F", "default": 98.6},
    "Oxygen Saturation": {"min": 65.0, "max": 100.0, "unit": "%", "default": 97.0},
}

RANDOM_STATE = 42
TEST_SIZE = 0.20

SYNTHETIC_DATA_NOTICE = (
    "Demonstration Notice: This application uses a clearly labelled synthetic demonstration "
    "dataset generated for educational and planning prototype purposes. Predictions must not "
    "be interpreted as real clinical or hospital outcomes."
)

