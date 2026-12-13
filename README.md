# CareFlow Analytics – Hospital Length-of-Stay Prediction Using Machine Learning

A complete, modular, beginner-friendly Machine Learning and Streamlit web application project that predicts how many days a patient is expected to stay in a hospital (`Length of Stay`) based on admission details and clinical vitals.

> **Important Synthetic Data Notice:**  
> The original uploaded notebook (`Hospital_Stay_Prediction_original.ipynb`) used a dataset containing `Billing Amount`, `Age`, `Gender`, `Blood Type`, `Medical Condition`, `Admission Type`, `Medication`, and `Test Results`, without a `Length of Stay` column or admission/discharge dates, and fell back to `Billing Amount` as the target.  
> In this improved project, **`Billing Amount` is NOT used**. Instead, a clearly labelled **synthetic demonstration dataset** (`data/synthetic_hospital_stay_data.csv`) with realistic patient features and a generated `Length of Stay` target is used. **Predictions are for educational and resource-planning demonstration only and must not be treated as real medical or hospital outcomes.**

---

## 1. Project Objectives
- Estimate patient hospital stay duration (`Length of Stay` in days) at admission.
- Support advance hospital bed capacity and ward planning.
- Improve clinical resource and staffing allocation.
- Compare **Multiple Linear Regression** and **Decision Tree Regression** fairly on the same preprocessed train-test split.

---

## 2. Improvements Over the Original Notebook
1. **Removed `Billing Amount` Fallback Target:** Replaced with an explicit `Length of Stay` target in a documented synthetic demonstration dataset.
2. **Removed Google Colab Dependencies:** Eliminated `google.colab.files.upload()` and `files.download()` so everything runs natively in VS Code and local Python environments.
3. **Aligned Input Features:** Uses the 7 requested patient inputs (`Age`, `Admission Type`, `Diagnosis Category`, `Heart Rate`, `Blood Pressure`, `Body Temperature`, `Oxygen Saturation`).
4. **Complete Data Cleaning & Outlier Analysis:** Added whitespace trimming, duplicate detection/removal, missing-value auditing, and IQR outlier inspection.
5. **Expanded EDA Suite:** Added all 7 required visualizations (Age, Admission Type, Diagnosis Category, Length of Stay distributions, Average Stay by Admission Type and Diagnosis Category, and Correlation Heatmap).
6. **Input Validation & Safety:** Validates user inputs against valid categories and clinical ranges before running predictions.
7. **Production-Style Project Structure & UI:** Modularized into `src/`, added a CLI training pipeline (`train_model.py`), persisted models with `joblib`, and built a clean white-and-light-blue 6-page Streamlit dashboard (`app.py`).

---

## 3. Project Folder Structure

```text
Hospital-Stay-Prediction/
├── .gitignore                              # Excludes venv, caches, temp files, secrets & private data
├── .streamlit/
│   └── config.toml                         # Hospital light theme & Streamlit Cloud config
├── app.py                                  # Main Streamlit web application (6-page dashboard)
├── train_model.py                          # CLI script to generate data, train & evaluate models, and save .pkl files
├── requirements.txt                        # Runtime Python package dependencies
├── README.md                               # Project documentation, deployment & interview guide
├── data/
│   ├── synthetic_hospital_stay_data.csv    # Clearly labelled synthetic demonstration dataset
│   └── DATA_CARD.md                        # Schema, units, and synthetic generation notes
├── models/
│   ├── linear_regression_model.pkl         # Saved Multiple Linear Regression Pipeline (Joblib)
│   ├── decision_tree_model.pkl             # Saved Decision Tree Regression Pipeline (Joblib)
│   ├── model_comparison_results.csv        # Saved MAE, RMSE, and R² comparison metrics
│   └── training_metadata.json              # Cleaning report, split sizes, and outlier stats
├── notebooks/
│   ├── Hospital_Stay_Prediction_original.ipynb  # Original uploaded Colab notebook (reference)
│   └── Hospital_Stay_Prediction_improved.ipynb  # Improved local Jupyter notebook
└── src/
    ├── __init__.py
    ├── config.py                           # Central paths, feature lists, and validation bounds
    ├── data_generator.py                   # Reproducible synthetic dataset generator
    ├── preprocessing.py                    # Cleaning, IQR outlier check, ColumnTransformer, split
    ├── eda.py                              # Matplotlib & Seaborn hospital-themed charts
    └── modeling.py                         # Training, evaluation, Joblib load/save, validation & prediction
```

---

## 4. Input Features & Target Variable

| Feature | Type | Unit / Allowed Values | Notes |
| :--- | :--- | :--- | :--- |
| `Age` | Numeric | `1 – 110` years | Patient age at admission |
| `Admission Type` | Categorical | `Emergency`, `Urgent`, `Elective` | Urgency of hospital admission |
| `Diagnosis Category` | Categorical | 8 clinical categories | Primary diagnosis group |
| `Heart Rate` | Numeric | `35 – 200` bpm | Generated synthetic clinical vital |
| `Blood Pressure` | Numeric | `60 – 240` mmHg | Generated synthetic systolic BP |
| `Body Temperature` | Numeric | `94.0 – 107.0` °F | Generated synthetic temperature |
| `Oxygen Saturation` | Numeric | `65.0 – 100.0` % | Generated synthetic SpO2 |
| `Length of Stay` | **Target** | Days (`1.0 – 30.0`) | Synthetic stay duration target |

---

 ## 5. 🌐 Live Demo

**CareFlow Analytics – Hospital Length-of-Stay Prediction**

Explore the deployed Machine Learning application here:

🚀 [**Open CareFlow Analytics – Live Application**](https://hospital-stay-prediction-jcvbrmiuomjy9d3wpwm7em.streamlit.app/)

> Note: This project uses a synthetic demonstration dataset for educational purposes. Predictions are not real clinical outcomes.

## 💻 Source Code

[View Project on GitHub](https://github.com/bhagyashreepatill/Hospital-Stay-Prediction)

