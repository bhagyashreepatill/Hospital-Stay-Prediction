# Dataset Documentation (`synthetic_hospital_stay_data.csv`)

## Important Notice: Synthetic Demonstration Dataset
The original uploaded notebook (`Hospital_Stay_Prediction_code.ipynb`) used a file containing `Age`, `Gender`, `Blood Type`, `Medical Condition`, `Billing Amount`, `Admission Type`, `Medication`, and `Test Results`, without an actual `Length of Stay` column or admission/discharge dates, and fell back to predicting `Billing Amount`.

Per project requirements:
- **`Billing Amount` is NOT used as a target variable.**
- Because the original dataset did not contain `Length of Stay` or patient vitals, a **clearly labelled synthetic demonstration dataset** (`data/synthetic_hospital_stay_data.csv`) was generated reproducibly via `src/data_generator.py`.
- Predictions from this dataset are for **educational and hospital resource-planning demonstration only** and must not be presented as real clinical or hospital outcomes.

## Feature Schema

| Column Name | Type | Description / Unit | Availability / Origin |
| :--- | :--- | :--- | :--- |
| `Age` | Numeric (int) | Patient age in years (1–95) | Synthetic (replaces original `Age` distribution) |
| `Admission Type` | Categorical | `Emergency`, `Urgent`, `Elective` | Synthetic (aligned with original feature concept) |
| `Diagnosis Category` | Categorical | 8 clinical condition groups (e.g., Respiratory Infection, Cardiac Condition) | Synthetic (aligned with `Medical Condition`) |
| `Heart Rate` | Numeric (float) | Resting/admission heart rate in beats per minute (`bpm`) | Synthetic (generated clinical vital; unavailable in original CSV) |
| `Blood Pressure` | Numeric (float) | Systolic blood pressure in `mmHg` | Synthetic (generated clinical vital; unavailable in original CSV) |
| `Body Temperature` | Numeric (float) | Body temperature in degrees Fahrenheit (`°F`) | Synthetic (generated clinical vital; unavailable in original CSV) |
| `Oxygen Saturation` | Numeric (float) | Peripheral oxygen saturation (`SpO2 %`) | Synthetic (generated clinical vital; unavailable in original CSV) |
| `Length of Stay` | Numeric (float, **Target**) | Hospital stay duration in days (`1.0`–`30.0`) | Synthetic target generated from clinical severity rules + noise |

## Data Quality Characteristics Included for Pipeline Demonstration
- ~1.5% missing values injected in selected columns so `SimpleImputer` (median for numerical, most-frequent for categorical) is genuinely exercised.
- ~1.2% duplicate rows injected so `drop_duplicates()` actively cleans duplicate records.

