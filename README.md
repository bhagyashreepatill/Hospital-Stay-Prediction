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

## 5. Installation & Execution Instructions (VS Code / Terminal)

### Step 1: Open the project folder in terminal
```powershell
cd "Hospital-Stay-Prediction"
```

### Step 2: (Optional but recommended) Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Train both Machine Learning models and save Joblib artifacts
```powershell
python train_model.py
```

### Step 5: Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
If `streamlit` is not recognized on your PATH, run:
```powershell
python -m streamlit run app.py
```
Then open the local URL printed in your terminal (usually `http://localhost:8501`).

### Step 6: (Optional) Run the improved Jupyter Notebook
```powershell
pip install notebook
jupyter notebook notebooks/Hospital_Stay_Prediction_improved.ipynb
```

---

## 6. GitHub & Streamlit Community Cloud Deployment

### Upload to GitHub (from inside `Hospital-Stay-Prediction/`)
Make sure you initialize git inside `Hospital-Stay-Prediction/` so `app.py` and `requirements.txt` sit at the repository root:
```powershell
cd "Hospital-Stay-Prediction"
git init
git add .
git commit -m "Initial commit: CareFlow Analytics Hospital Length-of-Stay Prediction"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

What is included vs. excluded:
- **Included:** `app.py`, `train_model.py`, `requirements.txt`, `README.md`, `.streamlit/config.toml`, `src/`, `data/synthetic_hospital_stay_data.csv`, `data/DATA_CARD.md`, `models/*.pkl`, `models/*.csv`, `models/*.json`, and `notebooks/`.
- **Excluded (via `.gitignore`):** virtual environments (`.venv/`, `venv/`), `__pycache__/`, `.ipynb_checkpoints/`, `.env`, `.streamlit/secrets.toml`, `data/private/`, logs, and temp/editor files.

### Deploy on Streamlit Community Cloud
1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
2. Click **Create app** (or **New app**).
3. Select your GitHub repository and branch (`main`).
4. Set **Main file path** to `app.py` (or `Hospital-Stay-Prediction/app.py` if you uploaded the parent folder).
5. Click **Deploy!**. Streamlit Cloud will install dependencies from `requirements.txt` and launch `app.py`.
   *(Note: If the cloud environment runs a different `scikit-learn` version than the pickled `.pkl` files, `src/modeling.py` automatically detects the mismatch and retrains compatible pipelines cleanly from `data/synthetic_hospital_stay_data.csv`.)*

---

## 7. Model Evaluation Summary (Observed Test Set Results)

Evaluated on the exact same 80/20 train-test split (`2,400` training rows, `600` test rows, `random_state=42`):

| Model | MAE (Days) | RMSE (Days) | R² Score |
| :--- | :---: | :---: | :---: |
| Multiple Linear Regression | 0.9842 | 1.2506 | 0.7931 |
| **Decision Tree Regression** | **0.9560** | **1.2223** | **0.8024** |

**Why Decision Tree Regression performs better here:**  
Decision Tree Regression achieves lower MAE and RMSE and a higher R² Score because hospital stay duration responds to **nonlinear clinical thresholds** (for example, low oxygen saturation below 90%, high fever above 101.5°F, or elderly emergency cardiac/respiratory admissions), which tree splits model more accurately than a single global linear plane.

---

## 8. Project Workflow Explained Simply (For B.Tech Review / Viva / Interview)

If you are presenting this project in a review or interview, you can explain the workflow in 6 clear steps:

1. **Problem Statement:** Hospitals need to know in advance how many days an incoming patient might occupy a bed so they can manage ward capacity, ICU beds, and nursing schedules.
2. **Data Understanding & Cleaning:** We load the patient records, strip extra spaces, detect and drop duplicate rows (`36` removed in our synthetic run), check missing values (`236` missing entries handled safely), and inspect outliers using the IQR method.
3. **Exploratory Data Analysis (EDA):** We visualize age, admission type, diagnosis category, length of stay distributions, average stay by admission/diagnosis, and feature correlations to see which clinical factors drive longer hospital stays.
4. **Preprocessing Pipeline (`ColumnTransformer` + `Pipeline`):** Instead of manually encoding columns and risking data leakage, we bundle `SimpleImputer(strategy="median")` for numerical vitals and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for categorical columns inside a scikit-learn `Pipeline`.
5. **Model Training & Evaluation:** We split the data 80% training / 20% testing (`random_state=42`) and train both **Multiple Linear Regression** and **Decision Tree Regression** on the exact same split. We compare them using **MAE** (average error in days), **RMSE** (penalizes larger errors), and **R² Score** (proportion of variance explained).
6. **Deployment & Persistence (`Joblib` + `Streamlit`):** Both trained pipelines are saved as `.pkl` files with `joblib` so the Streamlit web app loads them instantly for real-time validated patient predictions without retraining every time.
7. ## 🌐 Live Demo

**CareFlow Analytics – Hospital Length-of-Stay Prediction**

Explore the deployed Machine Learning application here:

🚀 [**Open CareFlow Analytics – Live Application**](https://hospital-stay-prediction-jcvbrmiuomjy9d3wpwm7em.streamlit.app/)

> Note: This project uses a synthetic demonstration dataset for educational purposes. Predictions are not real clinical outcomes.

## 💻 Source Code

[View Project on GitHub](https://github.com/bhagyashreepatill/Hospital-Stay-Prediction)

