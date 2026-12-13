"""
Data loading, cleaning, outlier detection, and scikit-learn preprocessing pipelines.

Built directly on the preprocessing approach from the original notebook
(duplicate removal, whitespace trimming, missing-value imputation, OneHotEncoder,
ColumnTransformer, and train-test split), cleanly modularized for reuse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_generator import generate_synthetic_dataset


def load_dataset(filepath: Path = DATASET_PATH, generate_if_missing: bool = True) -> pd.DataFrame:
    """
    Load the hospital stay dataset from disk.
    If the synthetic demonstration file does not yet exist and generate_if_missing=True,
    it is generated reproducibly.
    """
    if not filepath.exists():
        if generate_if_missing:
            return generate_synthetic_dataset(output_path=filepath)
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    return pd.read_csv(filepath)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Perform standard data cleaning steps:
    1. Strip extra whitespace from column names and string values.
    2. Count and remove duplicate rows.
    3. Ensure numeric columns and target are numeric and non-negative where required.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned dataframe and a structured summary of cleaning actions.
    """
    cleaned = df.copy()
    initial_rows = int(len(cleaned))

    # Strip column names and string columns (preserving NaN values)
    cleaned.columns = cleaned.columns.str.strip()
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].apply(
            lambda val: val.strip() if isinstance(val, str) else val
        )

    missing_before = {col: int(cnt) for col, cnt in cleaned.isnull().sum().items()}
    duplicate_count = int(cleaned.duplicated().sum())

    # Remove duplicate rows
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Coerce target and numeric feature columns safely
    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
        cleaned = cleaned[cleaned[TARGET_COLUMN] >= 0].reset_index(drop=True)

    for col in NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    report = {
        "initial_rows": initial_rows,
        "cleaned_rows": int(len(cleaned)),
        "duplicates_removed": duplicate_count,
        "missing_values_raw": missing_before,
        "total_missing_raw": int(sum(missing_before.values())),
    }
    return cleaned, report


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Detect outliers in numeric columns using the Interquartile Range (IQR) rule:
    values outside [Q1 - 1.5 * IQR, Q3 + 1.5 * IQR].
    """
    if columns is None:
        columns = [c for c in NUMERIC_FEATURES + [TARGET_COLUMN] if c in df.columns]

    rows: list[dict[str, Any]] = []
    for col in columns:
        series = df[col].dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round((outlier_count / len(series)) * 100.0, 2)

        rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "Lower Bound": round(lower_bound, 2),
                "Upper Bound": round(upper_bound, 2),
                "Outlier Count": outlier_count,
                "Outlier %": outlier_pct,
            }
        )

    return pd.DataFrame(rows)


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """
    Create the scikit-learn ColumnTransformer preprocessing pipeline:
    - Numerical features: median imputation
    - Categorical features: most-frequent imputation + OneHotEncoder(handle_unknown='ignore')
    """
    num_cols = numeric_features if numeric_features is not None else NUMERIC_FEATURES
    cat_cols = categorical_features if categorical_features is not None else CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )
    return preprocessor


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Separate features (X) and target (y), then split into identical train and test sets
    so both regression models are evaluated fairly on the exact same data.
    """
    missing_required = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_required:
        raise ValueError(f"Dataset is missing required columns: {missing_required}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test

