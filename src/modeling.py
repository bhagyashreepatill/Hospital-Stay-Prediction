"""
Model training, evaluation, persistence (Joblib), input validation, and prediction utilities.

Trains and compares:
1. Multiple Linear Regression (LinearRegression)
2. Decision Tree Regression (DecisionTreeRegressor)

Both models use the exact same ColumnTransformer preprocessing pipeline and
identical train/test split so evaluation metrics (MAE, RMSE, R2) are strictly comparable.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    ADMISSION_TYPES,
    BASE_DIR,
    CATEGORICAL_FEATURES,
    COMPARISON_RESULTS_PATH,
    DATASET_PATH,
    DIAGNOSIS_CATEGORIES,
    FEATURE_COLUMNS,
    FEATURE_LIMITS,
    LINEAR_MODEL_PATH,
    METADATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
    TREE_MODEL_PATH,
)
from src.preprocessing import (
    build_preprocessor,
    clean_dataset,
    detect_outliers_iqr,
    load_dataset,
    prepare_train_test_data,
)

MODEL_NAMES = {
    "linear": "Multiple Linear Regression",
    "tree": "Decision Tree Regression",
}


def evaluate_regression_model(actual: pd.Series | np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R² Score for regression predictions."""
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = float(r2_score(actual, predicted))
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2 Score": round(r2, 4),
    }


def train_and_evaluate_models(
    dataset_path: Path = DATASET_PATH,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """
    End-to-end training pipeline:
    1. Load and clean dataset.
    2. Split into training (80%) and testing (20%) sets.
    3. Build and train Multiple Linear Regression and Decision Tree Regression pipelines.
    4. Evaluate both models on the test set using MAE, RMSE, and R² Score.
    5. Optionally persist models (.pkl), comparison table (.csv), and metadata (.json).
    """
    raw_df = load_dataset(dataset_path)
    cleaned_df, cleaning_report = clean_dataset(raw_df)
    outliers_df = detect_outliers_iqr(cleaned_df)

    X_train, X_test, y_train, y_test = prepare_train_test_data(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # Model 1: Multiple Linear Regression
    linear_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", LinearRegression()),
        ]
    )
    linear_pipeline.fit(X_train, y_train)
    linear_preds = np.clip(linear_pipeline.predict(X_test), 0.5, None)
    linear_metrics = evaluate_regression_model(y_test, linear_preds)

    # Model 2: Decision Tree Regression (regularized to prevent severe overfitting)
    tree_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            (
                "model",
                DecisionTreeRegressor(
                    max_depth=9,
                    min_samples_split=12,
                    min_samples_leaf=6,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    tree_pipeline.fit(X_train, y_train)
    tree_preds = np.clip(tree_pipeline.predict(X_test), 0.5, None)
    tree_metrics = evaluate_regression_model(y_test, tree_preds)

    comparison_df = pd.DataFrame(
        [
            {"Model": MODEL_NAMES["linear"], **linear_metrics},
            {"Model": MODEL_NAMES["tree"], **tree_metrics},
        ]
    )

    # Determine best model using lowest RMSE (and tie-break by highest R2)
    if tree_metrics["RMSE"] < linear_metrics["RMSE"]:
        best_model_name = MODEL_NAMES["tree"]
    else:
        best_model_name = MODEL_NAMES["linear"]

    try:
        display_dataset_path = dataset_path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        display_dataset_path = dataset_path.name

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "dataset_path": display_dataset_path,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "best_model": best_model_name,
        "cleaning_report": cleaning_report,
        "outliers": outliers_df.to_dict(orient="records"),
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(linear_pipeline, LINEAR_MODEL_PATH)
        joblib.dump(tree_pipeline, TREE_MODEL_PATH)
        comparison_df.to_csv(COMPARISON_RESULTS_PATH, index=False)
        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    return {
        "linear_model": linear_pipeline,
        "tree_model": tree_pipeline,
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "y_test": y_test.reset_index(drop=True),
        "linear_preds": linear_preds,
        "tree_preds": tree_preds,
        "metadata": metadata,
    }


def load_saved_models() -> dict[str, Any]:
    """
    Load persisted models, evaluation results, and metadata from disk.
    If artifacts do not exist yet or were serialized with an incompatible
    scikit-learn version (e.g., on Streamlit Community Cloud), retrains cleanly.
    """
    required_files = [
        LINEAR_MODEL_PATH,
        TREE_MODEL_PATH,
        COMPARISON_RESULTS_PATH,
        METADATA_PATH,
    ]
    if not all(path.exists() for path in required_files):
        return train_and_evaluate_models(save_artifacts=True)

    try:
        comparison_df = pd.read_csv(COMPARISON_RESULTS_PATH)
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        saved_sklearn = metadata.get("sklearn_version")
        if saved_sklearn and saved_sklearn != sklearn.__version__:
            return train_and_evaluate_models(save_artifacts=True)

        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            linear_model = joblib.load(LINEAR_MODEL_PATH)
            tree_model = joblib.load(TREE_MODEL_PATH)
    except Exception:
        return train_and_evaluate_models(save_artifacts=True)

    # Recompute test predictions on the deterministic split for residual/scatter plots
    raw_df = load_dataset(DATASET_PATH)
    cleaned_df, _ = clean_dataset(raw_df)
    _, X_test, _, y_test = prepare_train_test_data(
        cleaned_df,
        test_size=metadata.get("test_size", TEST_SIZE),
        random_state=metadata.get("random_state", RANDOM_STATE),
    )
    linear_preds = np.clip(linear_model.predict(X_test), 0.5, None)
    tree_preds = np.clip(tree_model.predict(X_test), 0.5, None)

    return {
        "linear_model": linear_model,
        "tree_model": tree_model,
        "comparison_df": comparison_df,
        "best_model_name": metadata["best_model"],
        "y_test": y_test.reset_index(drop=True),
        "linear_preds": linear_preds,
        "tree_preds": tree_preds,
        "metadata": metadata,
    }


def validate_patient_input(patient_data: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Validate patient input values before passing them to a regression pipeline.
    Returns (is_valid, list_of_error_messages).
    """
    errors: list[str] = []

    for col in FEATURE_COLUMNS:
        if col not in patient_data or patient_data[col] is None:
            errors.append(f"Missing required field: '{col}'.")

    if errors:
        return False, errors

    # Categorical checks
    if patient_data["Admission Type"] not in ADMISSION_TYPES:
        errors.append(
            f"Admission Type must be one of {ADMISSION_TYPES}."
        )
    if patient_data["Diagnosis Category"] not in DIAGNOSIS_CATEGORIES:
        errors.append(
            f"Diagnosis Category must be one of {DIAGNOSIS_CATEGORIES}."
        )

    # Numeric checks
    for col, bounds in FEATURE_LIMITS.items():
        val = patient_data[col]
        try:
            num_val = float(val)
        except (TypeError, ValueError):
            errors.append(f"{col} must be a numeric value.")
            continue

        if np.isnan(num_val) or np.isinf(num_val):
            errors.append(f"{col} cannot be NaN or infinite.")
            continue

        if num_val < bounds["min"] or num_val > bounds["max"]:
            errors.append(
                f"{col} ({num_val}) is outside valid range [{bounds['min']}, {bounds['max']}] {bounds['unit']}."
            )

    return len(errors) == 0, errors


def predict_patient_stay(
    patient_data: dict[str, Any],
    model_choice: str,
    models_bundle: dict[str, Any] | None = None,
) -> float:
    """
    Validate patient inputs and predict hospital Length of Stay (in days).

    Parameters
    ----------
    patient_data : dict
        Dictionary containing the 7 required patient features.
    model_choice : str
        Either "Multiple Linear Regression" or "Decision Tree Regression".
    models_bundle : dict | None
        Optional pre-loaded dictionary from `load_saved_models()`.
    """
    is_valid, errors = validate_patient_input(patient_data)
    if not is_valid:
        raise ValueError("Invalid patient input:\n- " + "\n- ".join(errors))

    bundle = models_bundle if models_bundle is not None else load_saved_models()

    if model_choice == MODEL_NAMES["linear"]:
        model = bundle["linear_model"]
    elif model_choice == MODEL_NAMES["tree"]:
        model = bundle["tree_model"]
    else:
        raise ValueError(
            f"Unsupported model '{model_choice}'. Choose '{MODEL_NAMES['linear']}' or '{MODEL_NAMES['tree']}'."
        )

    input_df = pd.DataFrame([{col: patient_data[col] for col in FEATURE_COLUMNS}])
    raw_pred = float(model.predict(input_df)[0])
    # Hospital stay duration cannot be negative or below 0.5 days for an admitted patient
    return round(max(0.5, raw_pred), 2)


def plot_metric_comparison_bars(comparison_df: pd.DataFrame) -> plt.Figure:
    """Create side-by-side bar charts for MAE, RMSE, and R² Score."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    metrics = ["MAE", "RMSE", "R2 Score"]
    titles = [
        "MAE (Lower is Better)",
        "RMSE (Lower is Better)",
        "R² Score (Higher is Better)",
    ]
    colors = ["#0B5ED7", "#0EA5E9"]

    models = comparison_df["Model"].tolist()
    short_labels = ["Linear\nRegression", "Decision Tree\nRegression"]

    for ax, metric, title in zip(axes, metrics, titles):
        vals = comparison_df[metric].tolist()
        bars = ax.bar(short_labels, vals, color=colors, width=0.52)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#1E3A5F",
                xytext=(0, 4),
                textcoords="offset points",
            )
        max_h = max(vals) if max(vals) > 0 else 1.0
        ax.set_ylim(min(0.0, min(vals) * 1.15), max_h * 1.22)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#1E3A5F", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.5, color="#E2E8F0")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(
    y_test: pd.Series | np.ndarray,
    linear_preds: np.ndarray,
    tree_preds: np.ndarray,
) -> plt.Figure:
    """Plot Actual vs Predicted Length of Stay scatter charts for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    y_arr = np.asarray(y_test)
    min_val = float(min(y_arr.min(), linear_preds.min(), tree_preds.min()))
    max_val = float(max(y_arr.max(), linear_preds.max(), tree_preds.max()))

    specs = [
        (axes[0], linear_preds, "Multiple Linear Regression", "#3B82F6"),
        (axes[1], tree_preds, "Decision Tree Regression", "#0B5ED7"),
    ]

    for ax, preds, title, color in specs:
        ax.scatter(y_arr, preds, alpha=0.38, s=20, color=color, edgecolors="none")
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal Fit (y = x)")
        ax.set_title(f"{title}: Actual vs Predicted", fontsize=11.5, fontweight="bold", color="#1E3A5F")
        ax.set_xlabel("Actual Length of Stay (Days)", fontsize=10, color="#1E3A5F")
        ax.set_ylabel("Predicted Length of Stay (Days)", fontsize=10, color="#1E3A5F")
        ax.legend(frameon=False)
        ax.grid(True, linestyle="--", alpha=0.45, color="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig

