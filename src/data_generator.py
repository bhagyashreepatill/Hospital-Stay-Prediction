"""
Synthetic demonstration dataset generator for Hospital Length-of-Stay Prediction.

Why this exists:
The original uploaded notebook dataset contained Billing Amount, Gender, Blood Type,
Medical Condition, Admission Type, Medication, and Test Results, but lacked an actual
Length of Stay target and clinical vitals (Heart Rate, Blood Pressure, Body Temperature,
Oxygen Saturation). This module generates a clearly labelled synthetic dataset with
realistic clinical relationships, controlled noise, and a small fraction of missing
values and duplicate rows so the preprocessing pipeline is exercised end-to-end.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    ADMISSION_TYPES,
    DATASET_PATH,
    DIAGNOSIS_CATEGORIES,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def generate_synthetic_dataset(
    n_rows: int = 3000,
    seed: int = RANDOM_STATE,
    output_path: Path | None = DATASET_PATH,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic hospital admission dataset.

    Parameters
    ----------
    n_rows : int
        Number of base synthetic patient records to generate before adding
        a small number of duplicate records for data-cleaning demonstration.
    seed : int
        Random seed for reproducibility.
    output_path : Path | None
        Optional CSV destination path. If provided, writes the dataset to disk.

    Returns
    -------
    pd.DataFrame
        Generated raw synthetic dataset (including intentional missing values
        and duplicate rows for preprocessing demonstration).
    """
    rng = np.random.default_rng(seed)

    # Generate Admission Type and Diagnosis Category with realistic hospital proportions
    admission_probs = [0.42, 0.31, 0.27]  # Emergency, Urgent, Elective
    admission_types = rng.choice(ADMISSION_TYPES, size=n_rows, p=admission_probs)

    diagnosis_probs = [0.17, 0.15, 0.14, 0.13, 0.10, 0.11, 0.12, 0.08]
    diagnoses = rng.choice(DIAGNOSIS_CATEGORIES, size=n_rows, p=diagnosis_probs)

    # Age distribution skewed slightly toward adult/older patients
    ages = np.clip(np.round(rng.normal(loc=52, scale=19, size=n_rows)), 1, 95).astype(int)

    # Vitals conditioned moderately on admission severity and age
    severity_shift = np.where(
        admission_types == "Emergency",
        1.0,
        np.where(admission_types == "Urgent", 0.45, 0.0),
    )

    # Heart Rate (bpm)
    heart_rate = np.clip(
        np.round(rng.normal(loc=78, scale=13, size=n_rows) + severity_shift * 14),
        45,
        165,
    )

    # Systolic Blood Pressure (mmHg)
    blood_pressure = np.clip(
        np.round(
            rng.normal(loc=122, scale=16, size=n_rows)
            + (ages - 45) * 0.25
            + np.where(diagnoses == "Cardiac Condition", 14, 0)
        ),
        75,
        210,
    )

    # Body Temperature (°F)
    body_temperature = np.clip(
        np.round(
            rng.normal(loc=98.6, scale=0.85, size=n_rows)
            + np.where(diagnoses == "Respiratory Infection", 1.3, 0.0)
            + severity_shift * 0.7,
            1,
        ),
        95.5,
        104.8,
    )

    # Oxygen Saturation (%)
    oxygen_saturation = np.clip(
        np.round(
            rng.normal(loc=97.2, scale=2.1, size=n_rows)
            - np.where(diagnoses == "Respiratory Infection", 3.5, 0.0)
            - np.where(diagnoses == "Cardiac Condition", 1.8, 0.0)
            - severity_shift * 1.4,
            1,
        ),
        78.0,
        100.0,
    )

    # Construct synthetic Length of Stay (days) using interpretable clinical rules
    # Base stay by diagnosis category
    diagnosis_base_days = {
        "Minor Observation": 1.4,
        "Orthopedic Injury": 3.8,
        "Gastrointestinal Disorder": 3.4,
        "General Surgery": 4.5,
        "Diabetes Complications": 4.2,
        "Respiratory Infection": 5.0,
        "Cardiac Condition": 6.2,
        "Neurological Disorder": 6.8,
    }
    base_los = np.array([diagnosis_base_days[d] for d in diagnoses], dtype=float)

    # Admission type multiplier / offset
    admission_offset = np.where(
        admission_types == "Emergency",
        2.3,
        np.where(admission_types == "Urgent", 1.1, 0.0),
    )

    # Age effect (nonlinear increase for elderly patients)
    age_effect = 0.025 * np.maximum(ages - 25, 0) + np.where(ages >= 70, 1.4, 0.0)

    # Vital-sign clinical risk penalties (nonlinear thresholds)
    hypoxia_penalty = np.where(
        oxygen_saturation < 90,
        3.6,
        np.where(oxygen_saturation < 94, 1.5, 0.0),
    )
    fever_penalty = np.where(
        body_temperature >= 101.5,
        2.1,
        np.where(body_temperature >= 100.0, 0.9, 0.0),
    )
    tachycardia_penalty = np.where(
        (heart_rate >= 110) | (heart_rate <= 52),
        1.6,
        0.0,
    )
    bp_penalty = np.where(
        (blood_pressure >= 160) | (blood_pressure <= 90),
        1.5,
        0.0,
    )

    # Interaction term: elderly emergency cardiac/respiratory stays longer
    interaction_penalty = np.where(
        (admission_types == "Emergency")
        & (ages >= 65)
        & np.isin(diagnoses, ["Cardiac Condition", "Respiratory Infection", "Neurological Disorder"]),
        2.2,
        0.0,
    )

    noise = rng.normal(loc=0.0, scale=0.85, size=n_rows)
    length_of_stay = (
        base_los
        + admission_offset
        + age_effect
        + hypoxia_penalty
        + fever_penalty
        + tachycardia_penalty
        + bp_penalty
        + interaction_penalty
        + noise
    )
    length_of_stay = np.clip(np.round(length_of_stay, 1), 1.0, 30.0)

    df = pd.DataFrame(
        {
            "Age": ages,
            "Admission Type": admission_types,
            "Diagnosis Category": diagnoses,
            "Heart Rate": heart_rate,
            "Blood Pressure": blood_pressure,
            "Body Temperature": body_temperature,
            "Oxygen Saturation": oxygen_saturation,
            TARGET_COLUMN: length_of_stay,
        }
    )

    # Inject ~1.5% realistic missing values across selected feature columns
    # so missing value detection & imputation steps are genuinely demonstrated.
    missing_cols = ["Heart Rate", "Blood Pressure", "Body Temperature", "Oxygen Saturation", "Admission Type"]
    for col in missing_cols:
        mask = rng.random(len(df)) < 0.015
        df.loc[mask, col] = np.nan

    # Inject ~1.2% duplicate rows so duplicate detection & removal are demonstrated.
    n_duplicates = max(10, int(0.012 * n_rows))
    dup_indices = rng.choice(df.index, size=n_duplicates, replace=False)
    df = pd.concat([df, df.loc[dup_indices]], ignore_index=True)

    # Shuffle rows deterministically
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    generated = generate_synthetic_dataset()
    print(f"Generated synthetic dataset at {DATASET_PATH} with shape {generated.shape}")

