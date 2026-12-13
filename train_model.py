"""
Command-line training script for Hospital Length-of-Stay Prediction.

Generates/loads the synthetic demonstration dataset, runs data cleaning and
preprocessing, trains both Multiple Linear Regression and Decision Tree Regression
pipelines on the same train-test split, evaluates them using MAE, RMSE, and R² Score,
and saves the trained models and comparison metrics to `models/` using Joblib.
"""

from src.config import (
    COMPARISON_RESULTS_PATH,
    DATASET_PATH,
    LINEAR_MODEL_PATH,
    METADATA_PATH,
    SYNTHETIC_DATA_NOTICE,
    TREE_MODEL_PATH,
)
from src.data_generator import generate_synthetic_dataset
from src.modeling import predict_patient_stay, train_and_evaluate_models


def main() -> None:
    print("=" * 72)
    print("HOSPITAL LENGTH-OF-STAY PREDICTION - MODEL TRAINING PIPELINE")
    print("=" * 72)
    print(SYNTHETIC_DATA_NOTICE)
    print()

    # Ensure synthetic dataset exists
    if not DATASET_PATH.exists():
        df = generate_synthetic_dataset(output_path=DATASET_PATH)
        print(f"[1/4] Generated synthetic demonstration dataset: {DATASET_PATH} ({df.shape[0]} rows)")
    else:
        print(f"[1/4] Using existing dataset: {DATASET_PATH}")

    # Train and evaluate both models on identical train/test split
    print("[2/4] Cleaning data, building pipelines, and training regression models...")
    bundle = train_and_evaluate_models(dataset_path=DATASET_PATH, save_artifacts=True)
    meta = bundle["metadata"]
    cleaning = meta["cleaning_report"]

    print(
        f"      Raw rows: {cleaning['initial_rows']} | "
        f"Duplicates removed: {cleaning['duplicates_removed']} | "
        f"Missing values detected: {cleaning['total_missing_raw']} | "
        f"Cleaned rows: {cleaning['cleaned_rows']}"
    )
    print(f"      Train size: {meta['train_rows']} | Test size: {meta['test_rows']}")

    # Display evaluation comparison table
    print("\n[3/4] Model Evaluation Results (Held-out Test Set):")
    print("-" * 72)
    print(bundle["comparison_df"].to_string(index=False))
    print("-" * 72)
    print(f"Best Performing Model (lowest RMSE): {bundle['best_model_name']}")

    # Run a quick sanity prediction
    sample_patient = {
        "Age": 62,
        "Admission Type": "Emergency",
        "Diagnosis Category": "Respiratory Infection",
        "Heart Rate": 106,
        "Blood Pressure": 138,
        "Body Temperature": 101.4,
        "Oxygen Saturation": 91.0,
    }
    pred_days = predict_patient_stay(
        sample_patient,
        model_choice=bundle["best_model_name"],
        models_bundle=bundle,
    )
    print("\n[4/4] Saved Artifacts & Sample Prediction Verification:")
    print(f"      - Linear Regression Model : {LINEAR_MODEL_PATH}")
    print(f"      - Decision Tree Model     : {TREE_MODEL_PATH}")
    print(f"      - Comparison Results CSV  : {COMPARISON_RESULTS_PATH}")
    print(f"      - Training Metadata JSON  : {METADATA_PATH}")
    print(f"      - Sample Emergency Respiratory Patient Prediction ({bundle['best_model_name']}): {pred_days} days")
    print("=" * 72)


if __name__ == "__main__":
    main()

