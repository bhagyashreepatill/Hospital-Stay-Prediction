"""
Hospital Length-of-Stay Prediction - Streamlit Web Application

Provides a modern, clean white-and-light-blue hospital analytics dashboard with 6 pages:
1. Home Dashboard
2. Dataset Overview
3. Exploratory Data Analysis
4. Model Training and Comparison
5. Patient Stay Prediction
6. Project Conclusion
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (
    ADMISSION_TYPES,
    DATASET_PATH,
    DIAGNOSIS_CATEGORIES,
    FEATURE_COLUMNS,
    FEATURE_LIMITS,
    NUMERIC_FEATURES,
    SYNTHETIC_DATA_NOTICE,
    TARGET_COLUMN,
)
from src.eda import (
    plot_admission_type_distribution,
    plot_age_distribution,
    plot_avg_stay_by_admission,
    plot_avg_stay_by_diagnosis,
    plot_correlation_heatmap,
    plot_diagnosis_distribution,
    plot_los_distribution,
    plot_outlier_boxplots,
)
from src.modeling import (
    MODEL_NAMES,
    load_saved_models,
    plot_actual_vs_predicted,
    plot_metric_comparison_bars,
    predict_patient_stay,
    train_and_evaluate_models,
    validate_patient_input,
)
from src.preprocessing import clean_dataset, detect_outliers_iqr, load_dataset

# ---------------------------------------------------------------------------
# Page Configuration & Hospital Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Hospital Length-of-Stay Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean white and light-blue hospital dashboard CSS."""
    st.markdown(
        """
        <style>
        /* Main background & typography */
        .stApp {
            background-color: #F4F9FF;
            color: #1E3A5F;
            font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #EBF4FF 100%);
            border-right: 1px solid #D0E3FA;
        }

        /* Header banner */
        .hospital-banner {
            background: linear-gradient(135deg, #0B5ED7 0%, #0EA5E9 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(11, 94, 215, 0.16);
            margin-bottom: 1.25rem;
        }
        .hospital-banner h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hospital-banner p {
            margin: 0.4rem 0 0 0;
            font-size: 0.98rem;
            color: #EAF4FF;
        }

        /* KPI cards */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #D6E6FA;
            border-left: 5px solid #0B5ED7;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 3px 10px rgba(30, 58, 95, 0.05);
            margin-bottom: 0.8rem;
        }
        .kpi-label {
            font-size: 0.84rem;
            font-weight: 600;
            color: #527193;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0B5ED7;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.25rem;
        }

        /* Info/Disclaimer box */
        .notice-box {
            background-color: #E8F3FF;
            border: 1px solid #B6D4FE;
            border-left: 5px solid #0EA5E9;
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            color: #1E3A5F;
            font-size: 0.92rem;
            margin-bottom: 1rem;
        }

        /* Prediction result highlight card */
        .prediction-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #EBF5FF 100%);
            border: 2px solid #0B5ED7;
            border-radius: 14px;
            padding: 1.5rem;
            text-align: center;
            box-shadow: 0 8px 22px rgba(11, 94, 215, 0.12);
        }
        .prediction-days {
            font-size: 2.7rem;
            font-weight: 800;
            color: #0B5ED7;
            margin: 0.3rem 0;
        }

        /* Clean white section cards */
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #DCEAF9;
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 2px 8px rgba(30, 58, 95, 0.04);
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a consistent hospital-themed KPI metric card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_banner(title: str, subtitle: str) -> None:
    """Render top header banner for a page."""
    st.markdown(
        f"""
        <div class="hospital-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chart(fig: plt.Figure) -> None:
    """Display a Matplotlib figure and immediately close it to prevent memory leaks."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


@st.cache_data
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load raw dataset and return cleaned dataset + cleaning report."""
    raw_df = load_dataset(DATASET_PATH, generate_if_missing=True)
    cleaned_df, cleaning_report = clean_dataset(raw_df)
    return raw_df, cleaned_df, cleaning_report


@st.cache_resource
def get_models_bundle() -> dict:
    """Load persisted Joblib models and evaluation metrics."""
    return load_saved_models()


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home_dashboard(cleaned_df: pd.DataFrame, bundle: dict) -> None:
    render_banner(
        "Hospital Length-of-Stay Prediction System",
        "Decision-support dashboard for bed capacity forecasting, admission planning, and clinical resource management.",
    )
    st.markdown(f'<div class="notice-box"><strong>Synthetic Data Notice:</strong> {SYNTHETIC_DATA_NOTICE}</div>', unsafe_allow_html=True)

    comp_df = bundle["comparison_df"]
    best_name = bundle["best_model_name"]
    best_row = comp_df.loc[comp_df["Model"] == best_name].iloc[0]

    # Top KPI row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Cleaned Patient Records", f"{len(cleaned_df):,}", "Synthetic demonstration cohort")
    with col2:
        render_kpi_card("Average Stay Duration", f"{cleaned_df[TARGET_COLUMN].mean():.2f} Days", f"Median: {cleaned_df[TARGET_COLUMN].median():.2f} days")
    with col3:
        render_kpi_card("Best Performing Model", "Decision Tree" if "Decision Tree" in best_name else "Linear Reg.", f"RMSE: {best_row['RMSE']:.3f} days")
    with col4:
        render_kpi_card("Best Model R² Score", f"{best_row['R2 Score']:.3f}", f"MAE: {best_row['MAE']:.3f} days")

    st.markdown("### How This System Supports Hospital Operations")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="section-card">
                <h4>Key Operational Objectives</h4>
                <ul>
                    <li><strong>Bed Capacity Forecasting:</strong> Estimate expected inpatient stay days at admission time.</li>
                    <li><strong>Ward & ICU Allocation:</strong> Identify higher-stay Emergency and critical vital-sign admissions early.</li>
                    <li><strong>Staffing & Discharge Planning:</strong> Anticipate turnover windows across Diagnosis Categories.</li>
                    <li><strong>Model Transparency:</strong> Compare Multiple Linear Regression vs. Decision Tree Regression side-by-side.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="section-card">
                <h4>Input Features & Target Variable</h4>
                <ul>
                    <li><strong>Demographics & Admission:</strong> Age, Admission Type (Emergency, Urgent, Elective), Diagnosis Category</li>
                    <li><strong>Clinical Vitals:</strong> Heart Rate (bpm), Blood Pressure (mmHg), Body Temperature (°F), Oxygen Saturation (%)</li>
                    <li><strong>Target Variable:</strong> <code>Length of Stay</code> (number of days)</li>
                    <li><strong>Original Notebook Fix:</strong> Replaced fallback <code>Billing Amount</code> target with an explicit synthetic Length of Stay target.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Quick Snapshot: Stay Duration Overview")
    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        render_chart(plot_avg_stay_by_admission(cleaned_df))
    with chart_c2:
        render_chart(plot_los_distribution(cleaned_df))


def page_dataset_overview(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, cleaning_report: dict) -> None:
    render_banner(
        "Dataset Overview & Data Cleaning Report",
        "Inspect the synthetic hospital dataset schema, missing-value handling, duplicate removal, and outlier statistics.",
    )
    st.markdown(f'<div class="notice-box"><strong>Important:</strong> {SYNTHETIC_DATA_NOTICE}</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Raw Rows", f"{cleaning_report['initial_rows']:,}", "Before deduplication")
    with k2:
        render_kpi_card("Duplicates Removed", f"{cleaning_report['duplicates_removed']:,}", "Exact duplicate rows dropped")
    with k3:
        render_kpi_card("Missing Values Found", f"{cleaning_report['total_missing_raw']:,}", "Imputed inside ML pipeline")
    with k4:
        render_kpi_card("Final Clean Rows", f"{cleaning_report['cleaned_rows']:,}", f"{cleaned_df.shape[1]} columns")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Sample Records", "Missing Values & Types", "Summary Statistics", "Outlier Inspection (IQR)"]
    )

    with tab1:
        st.markdown("#### Filter & Preview Cleaned Dataset")
        f1, f2 = st.columns(2)
        with f1:
            selected_adm = st.multiselect("Filter by Admission Type", ADMISSION_TYPES, default=ADMISSION_TYPES)
        with f2:
            selected_diag = st.multiselect("Filter by Diagnosis Category", DIAGNOSIS_CATEGORIES, default=DIAGNOSIS_CATEGORIES)

        filtered_df = cleaned_df[
            cleaned_df["Admission Type"].isin(selected_adm)
            & cleaned_df["Diagnosis Category"].isin(selected_diag)
        ]
        st.caption(f"Showing {len(filtered_df):,} matching patient records (displaying top 50 rows below).")
        st.dataframe(filtered_df.head(50), width="stretch")

    with tab2:
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Missing Values in Raw Dataset")
            missing_df = pd.DataFrame(
                {
                    "Column": list(cleaning_report["missing_values_raw"].keys()),
                    "Missing Count": list(cleaning_report["missing_values_raw"].values()),
                }
            )
            missing_df["Imputation Strategy"] = missing_df["Column"].apply(
                lambda c: "Median (Numeric Pipeline)"
                if c in NUMERIC_FEATURES
                else ("Most Frequent (Categorical Pipeline)" if c != TARGET_COLUMN else "Drop if missing")
            )
            st.dataframe(missing_df, width="stretch", hide_index=True)

        with col_right:
            st.markdown("#### Column Data Types")
            dtype_df = pd.DataFrame(
                {
                    "Column": cleaned_df.columns,
                    "Data Type": [str(t) for t in cleaned_df.dtypes.values],
                    "Unique Values": [int(cleaned_df[c].nunique()) for c in cleaned_df.columns],
                }
            )
            st.dataframe(dtype_df, width="stretch", hide_index=True)

    with tab3:
        st.markdown("#### Descriptive Statistics (Numerical & Categorical)")
        st.dataframe(cleaned_df.describe(include="all").T, width="stretch")

    with tab4:
        st.markdown("#### IQR Outlier Detection Table")
        st.write(
            "Outliers are flagged using the Interquartile Range rule (`[Q1 - 1.5×IQR, Q3 + 1.5×IQR]`). "
            "Clinical extremes (e.g., high fever, low oxygen saturation, extended ICU stays) are retained "
            "because they represent valid high-severity cases rather than data entry corruption."
        )
        outliers_df = detect_outliers_iqr(cleaned_df)
        st.dataframe(outliers_df, width="stretch", hide_index=True)
        render_chart(plot_outlier_boxplots(cleaned_df))


def page_eda(cleaned_df: pd.DataFrame) -> None:
    render_banner(
        "Exploratory Data Analysis (EDA)",
        "Visual exploration of patient demographics, admission categories, clinical diagnoses, and stay duration patterns.",
    )

    with st.expander("Interactive Cohort Filter (Optional)", expanded=False):
        adm_filter = st.multiselect(
            "Select Admission Types to Include",
            ADMISSION_TYPES,
            default=ADMISSION_TYPES,
            key="eda_adm",
        )
        age_range = st.slider("Patient Age Range (Years)", 1, 95, (1, 95), key="eda_age")

    eda_df = cleaned_df[
        cleaned_df["Admission Type"].isin(adm_filter)
        & cleaned_df["Age"].between(age_range[0], age_range[1])
    ]

    if eda_df.empty:
        st.warning("No records match the selected filters. Adjust the filter criteria above.")
        return

    st.caption(f"Analyzing **{len(eda_df):,}** patient records based on current filter selection.")

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_chart(plot_age_distribution(eda_df))
    with r1c2:
        render_chart(plot_los_distribution(eda_df))

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        render_chart(plot_admission_type_distribution(eda_df))
    with r2c2:
        render_chart(plot_avg_stay_by_admission(eda_df))

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        render_chart(plot_diagnosis_distribution(eda_df))
    with r3c2:
        render_chart(plot_avg_stay_by_diagnosis(eda_df))

    st.markdown("### Feature Correlation Heatmap")
    _, center_col, _ = st.columns([1, 2.2, 1])
    with center_col:
        render_chart(plot_correlation_heatmap(eda_df))


def page_model_comparison(bundle: dict) -> None:
    render_banner(
        "Model Training & Performance Comparison",
        "Fair side-by-side comparison of Multiple Linear Regression and Decision Tree Regression on identical train/test splits.",
    )

    meta = bundle["metadata"]
    comp_df = bundle["comparison_df"]
    best_model_name = bundle["best_model_name"]

    # Optional live retraining button
    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.markdown(
            f"**Preprocessing Pipeline:** `ColumnTransformer` (Median Imputation for numeric features + "
            f"Most-Frequent Imputation & `OneHotEncoder` for categorical features) | "
            f"**Split:** {meta['train_rows']:,} train / {meta['test_rows']:,} test rows (80/20, `random_state={meta['random_state']}`)."
        )
    with top_r:
        if st.button("Retrain & Save Models", type="secondary", width="stretch"):
            with st.spinner("Retraining both regression pipelines and saving via Joblib..."):
                train_and_evaluate_models(save_artifacts=True)
                st.cache_resource.clear()
                st.rerun()

    # KPI comparison cards
    lin_row = comp_df[comp_df["Model"] == MODEL_NAMES["linear"]].iloc[0]
    tree_row = comp_df[comp_df["Model"] == MODEL_NAMES["tree"]].iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "MAE (Mean Absolute Error)",
            f"{tree_row['MAE']:.3f} vs {lin_row['MAE']:.3f}",
            f"Tree: {tree_row['MAE']:.3f} d | Linear: {lin_row['MAE']:.3f} d",
        )
    with c2:
        render_kpi_card(
            "RMSE (Root Mean Sq. Error)",
            f"{tree_row['RMSE']:.3f} vs {lin_row['RMSE']:.3f}",
            f"Tree: {tree_row['RMSE']:.3f} d | Linear: {lin_row['RMSE']:.3f} d",
        )
    with c3:
        render_kpi_card(
            "R² Score (Variance Explained)",
            f"{tree_row['R2 Score']:.3f} vs {lin_row['R2 Score']:.3f}",
            f"Winner: {best_model_name}",
        )

    st.markdown("### Evaluation Metrics Comparison Table")
    st.dataframe(
        comp_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2 Score": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    st.markdown("### Metric Comparison Bar Charts (MAE, RMSE, R² Score)")
    render_chart(plot_metric_comparison_bars(comp_df))

    st.markdown("### Actual vs Predicted Length of Stay")
    render_chart(
        plot_actual_vs_predicted(bundle["y_test"], bundle["linear_preds"], bundle["tree_preds"])
    )

    # Dynamic explanation based on actual computed numbers
    st.markdown("### Model Comparison Interpretation")
    if best_model_name == MODEL_NAMES["tree"]:
        st.success(
            f"**{best_model_name}** performs better on the held-out test set across all three metrics: "
            f"lower MAE (**{tree_row['MAE']:.4f}** vs **{lin_row['MAE']:.4f}** days), "
            f"lower RMSE (**{tree_row['RMSE']:.4f}** vs **{lin_row['RMSE']:.4f}** days), and "
            f"higher R² Score (**{tree_row['R2 Score']:.4f}** vs **{lin_row['R2 Score']:.4f}**). "
            "This happens because hospital length of stay depends on nonlinear clinical thresholds "
            "(such as low oxygen saturation, high fever, and elderly emergency interactions) that a Decision Tree captures naturally."
        )
    else:
        st.success(
            f"**{best_model_name}** achieves the lower RMSE (**{lin_row['RMSE']:.4f}** vs **{tree_row['RMSE']:.4f}** days) "
            f"and MAE (**{lin_row['MAE']:.4f}** vs **{tree_row['MAE']:.4f}** days) with R² = **{lin_row['R2 Score']:.4f}**."
        )


def page_prediction(bundle: dict) -> None:
    render_banner(
        "Interactive Patient Stay Prediction",
        "Enter patient demographics, admission details, and clinical vitals to estimate expected hospital stay duration.",
    )
    st.markdown(f'<div class="notice-box"><strong>Demonstration Disclaimer:</strong> {SYNTHETIC_DATA_NOTICE}</div>', unsafe_allow_html=True)

    col_form, col_result = st.columns([1.35, 1.0], gap="large")

    with col_form:
        st.markdown("### Patient Information Form")
        with st.form("prediction_form"):
            selected_model = st.selectbox(
                "Select Machine Learning Model",
                options=[MODEL_NAMES["tree"], MODEL_NAMES["linear"]],
                index=0 if bundle["best_model_name"] == MODEL_NAMES["tree"] else 1,
                help="Switch between Decision Tree Regression and Multiple Linear Regression.",
            )

            f_col1, f_col2 = st.columns(2)
            with f_col1:
                age = st.number_input(
                    "Patient Age (Years)",
                    min_value=int(FEATURE_LIMITS["Age"]["min"]),
                    max_value=int(FEATURE_LIMITS["Age"]["max"]),
                    value=int(FEATURE_LIMITS["Age"]["default"]),
                    step=1,
                )
                admission_type = st.selectbox("Admission Type", options=ADMISSION_TYPES, index=0)
                diagnosis = st.selectbox("Diagnosis Category", options=DIAGNOSIS_CATEGORIES, index=0)
                heart_rate = st.number_input(
                    "Heart Rate (bpm)",
                    min_value=int(FEATURE_LIMITS["Heart Rate"]["min"]),
                    max_value=int(FEATURE_LIMITS["Heart Rate"]["max"]),
                    value=int(FEATURE_LIMITS["Heart Rate"]["default"]),
                    step=1,
                )

            with f_col2:
                blood_pressure = st.number_input(
                    "Systolic Blood Pressure (mmHg)",
                    min_value=int(FEATURE_LIMITS["Blood Pressure"]["min"]),
                    max_value=int(FEATURE_LIMITS["Blood Pressure"]["max"]),
                    value=int(FEATURE_LIMITS["Blood Pressure"]["default"]),
                    step=1,
                )
                body_temp = st.number_input(
                    "Body Temperature (°F)",
                    min_value=float(FEATURE_LIMITS["Body Temperature"]["min"]),
                    max_value=float(FEATURE_LIMITS["Body Temperature"]["max"]),
                    value=float(FEATURE_LIMITS["Body Temperature"]["default"]),
                    step=0.1,
                    format="%.1f",
                )
                oxygen_sat = st.number_input(
                    "Oxygen Saturation (SpO2 %)",
                    min_value=float(FEATURE_LIMITS["Oxygen Saturation"]["min"]),
                    max_value=float(FEATURE_LIMITS["Oxygen Saturation"]["max"]),
                    value=float(FEATURE_LIMITS["Oxygen Saturation"]["default"]),
                    step=0.5,
                    format="%.1f",
                )

            submitted = st.form_submit_button("Predict Hospital Stay", type="primary", width="stretch")

    with col_result:
        st.markdown("### Prediction Output")
        if submitted:
            patient_input = {
                "Age": age,
                "Admission Type": admission_type,
                "Diagnosis Category": diagnosis,
                "Heart Rate": heart_rate,
                "Blood Pressure": blood_pressure,
                "Body Temperature": body_temp,
                "Oxygen Saturation": oxygen_sat,
            }
            is_valid, errors = validate_patient_input(patient_input)
            if not is_valid:
                for err in errors:
                    st.error(err)
            else:
                predicted_days = predict_patient_stay(
                    patient_input,
                    model_choice=selected_model,
                    models_bundle=bundle,
                )
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <div style="font-size:0.95rem; font-weight:600; color:#527193;">PREDICTED HOSPITAL STAY</div>
                        <div class="prediction-days">{predicted_days:.2f} Days</div>
                        <div style="font-size:0.92rem; color:#1E3A5F;">
                            <strong>Model Used:</strong> {selected_model}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Bed planning category indicator
                if predicted_days <= 3.0:
                    plan_note = "Short-Stay Planning (1–3 days): Standard ward bed allocation."
                elif predicted_days <= 7.0:
                    plan_note = "Moderate-Stay Planning (3–7 days): Coordinate multi-day ward & nursing schedule."
                else:
                    plan_note = "Extended-Stay Planning (>7 days): Reserve prolonged inpatient bed and specialist follow-up."
                st.info(plan_note)

                st.markdown("#### Patient Input Summary")
                summary_df = pd.DataFrame(
                    {
                        "Feature": FEATURE_COLUMNS,
                        "Entered Value": [str(patient_input[col]) for col in FEATURE_COLUMNS],
                    }
                )
                st.dataframe(summary_df, width="stretch", hide_index=True)
        else:
            st.markdown(
                """
                <div class="section-card">
                    <h4>Ready for Prediction</h4>
                    <p>Adjust the patient age, admission type, diagnosis category, and vital signs on the left,
                    choose a regression model, and click <strong>Predict Hospital Stay</strong>.</p>
                    <p style="font-size:0.88rem; color:#64748B;">
                    All inputs are validated against clinical safety ranges before inference, and predictions
                    use the persisted Joblib scikit-learn pipelines without retraining.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_conclusion(bundle: dict) -> None:
    render_banner(
        "Project Conclusion & Technical Summary",
        "Review of objectives, modeling results, engineering improvements over the initial notebook, and future scope.",
    )

    comp_df = bundle["comparison_df"]
    best_name = bundle["best_model_name"]
    best_row = comp_df.loc[comp_df["Model"] == best_name].iloc[0]

    st.markdown(
        f"""
        <div class="section-card">
            <h3>Summary of Findings</h3>
            <p>
                This project successfully converted the exploratory Colab notebook into a modular, reproducible,
                production-style Machine Learning application for predicting hospital <strong>Length of Stay (Days)</strong>.
            </p>
            <ul>
                <li><strong>Algorithms Compared:</strong> Multiple Linear Regression and Decision Tree Regression.</li>
                <li><strong>Evaluation Metrics:</strong> MAE, RMSE, and R² Score computed on an identical 80/20 test split.</li>
                <li><strong>Best Performing Model:</strong> <strong>{best_name}</strong>
                    (MAE = <code>{best_row['MAE']:.4f}</code> days, RMSE = <code>{best_row['RMSE']:.4f}</code> days, R² = <code>{best_row['R2 Score']:.4f}</code>).</li>
                <li><strong>Model Persistence:</strong> Trained pipelines are saved via <code>joblib</code> in <code>models/</code> for instant reuse.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="section-card">
                <h4>Improvements Over Original Notebook</h4>
                <ul>
                    <li>Removed <code>Billing Amount</code> fallback target and created a clearly documented synthetic Length-of-Stay dataset with clinical vitals.</li>
                    <li>Removed Google Colab dependencies (<code>files.upload</code>, <code>files.download</code>) so everything runs locally.</li>
                    <li>Added IQR outlier inspection, full 7-chart EDA suite, and strict input validation before prediction.</li>
                    <li>Modularized into <code>src/</code> packages, CLI training script (<code>train_model.py</code>), and a multi-page Streamlit dashboard.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="section-card">
                <h4>Limitations & Future Enhancements</h4>
                <ul>
                    <li><strong>Synthetic Data:</strong> Current model weights reflect simulated demonstration patterns, not real hospital EHR records.</li>
                    <li><strong>Ensemble Models:</strong> Future iterations can benchmark Random Forest, Gradient Boosting, or XGBoost on real anonymized clinical data.</li>
                    <li><strong>Confidence Intervals:</strong> Adding prediction intervals would further support hospital bed buffer planning.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Sidebar Navigation & App Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    raw_df, cleaned_df, cleaning_report = get_datasets()
    bundle = get_models_bundle()

    with st.sidebar:
        st.markdown("## 🏥 CareFlow Analytics")
        st.caption("Hospital Length-of-Stay Prediction")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            options=[
                "Home Dashboard",
                "Dataset Overview",
                "Exploratory Data Analysis",
                "Model Training and Comparison",
                "Patient Stay Prediction",
                "Project Conclusion",
            ],
        )
        st.markdown("---")
        st.info(
            f"**Active Best Model:**\n{bundle['best_model_name']}\n\n"
            f"**Dataset:** Synthetic Demo ({len(cleaned_df):,} rows)"
        )

    if page == "Home Dashboard":
        page_home_dashboard(cleaned_df, bundle)
    elif page == "Dataset Overview":
        page_dataset_overview(raw_df, cleaned_df, cleaning_report)
    elif page == "Exploratory Data Analysis":
        page_eda(cleaned_df)
    elif page == "Model Training and Comparison":
        page_model_comparison(bundle)
    elif page == "Patient Stay Prediction":
        page_prediction(bundle)
    elif page == "Project Conclusion":
        page_conclusion(bundle)


if __name__ == "__main__":
    main()

