"""
Exploratory Data Analysis (EDA) visualization helpers using Matplotlib and Seaborn.

All figures share a clean hospital-themed white and light-blue palette so they look
consistent both in standalone notebook runs and inside the Streamlit dashboard.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import NUMERIC_FEATURES, TARGET_COLUMN

# Consistent hospital palette
PRIMARY_BLUE = "#0B5ED7"
MID_BLUE = "#3B82F6"
LIGHT_BLUE = "#93C5FD"
TEAL_BLUE = "#0EA5E9"
NAVY_TEXT = "#1E3A5F"
GRID_COLOR = "#E2E8F0"


def _apply_hospital_style(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Apply clean, readable hospital-themed styling to a Matplotlib Axes."""
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=NAVY_TEXT, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10.5, color=NAVY_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10.5, color=NAVY_TEXT)
    ax.grid(axis="y", linestyle="--", alpha=0.55, color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_age_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot patient age histogram with KDE overlay."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.histplot(
        data=df,
        x="Age",
        bins=25,
        kde=True,
        color=MID_BLUE,
        edgecolor="white",
        ax=ax,
    )
    mean_age = df["Age"].mean()
    ax.axvline(mean_age, color="#DC2626", linestyle="--", linewidth=1.6, label=f"Mean: {mean_age:.1f} yrs")
    ax.legend(frameon=False)
    _apply_hospital_style(ax, "Patient Age Distribution", "Age (Years)", "Number of Patients")
    fig.tight_layout()
    return fig


def plot_admission_type_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot count distribution across Admission Types."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    order = df["Admission Type"].value_counts().index.tolist()
    palette = [PRIMARY_BLUE, TEAL_BLUE, LIGHT_BLUE][: len(order)]
    sns.countplot(data=df, x="Admission Type", order=order, hue="Admission Type", palette=palette, legend=False, ax=ax)

    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(
            f"{int(height):,}",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=NAVY_TEXT,
            xytext=(0, 4),
            textcoords="offset points",
        )

    _apply_hospital_style(ax, "Admission Type Distribution", "Admission Type", "Patient Count")
    fig.tight_layout()
    return fig


def plot_diagnosis_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot horizontal bar chart of Diagnosis Category counts."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    counts = df["Diagnosis Category"].value_counts().sort_values(ascending=True)
    bars = ax.barh(counts.index, counts.values, color=MID_BLUE, edgecolor="white")
    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{int(width):,}",
            (width, bar.get_y() + bar.get_height() / 2.0),
            ha="left",
            va="center",
            fontsize=9.2,
            color=NAVY_TEXT,
            xytext=(5, 0),
            textcoords="offset points",
        )
    ax.set_xlim(0, counts.max() * 1.12)
    _apply_hospital_style(ax, "Diagnosis Category Distribution", "Number of Patients", "Diagnosis Category")
    ax.grid(axis="x", linestyle="--", alpha=0.55, color=GRID_COLOR)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_los_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot distribution of Length of Stay (Days)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.histplot(
        data=df,
        x=TARGET_COLUMN,
        bins=28,
        kde=True,
        color=TEAL_BLUE,
        edgecolor="white",
        ax=ax,
    )
    median_los = df[TARGET_COLUMN].median()
    mean_los = df[TARGET_COLUMN].mean()
    ax.axvline(mean_los, color="#DC2626", linestyle="--", linewidth=1.5, label=f"Mean: {mean_los:.2f} days")
    ax.axvline(median_los, color=NAVY_TEXT, linestyle=":", linewidth=1.7, label=f"Median: {median_los:.2f} days")
    ax.legend(frameon=False)
    _apply_hospital_style(
        ax,
        "Distribution of Hospital Length of Stay",
        "Length of Stay (Days)",
        "Number of Patients",
    )
    fig.tight_layout()
    return fig


def plot_avg_stay_by_admission(df: pd.DataFrame) -> plt.Figure:
    """Plot average Length of Stay grouped by Admission Type."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    grouped = (
        df.groupby("Admission Type", as_index=False)[TARGET_COLUMN]
        .mean()
        .sort_values(TARGET_COLUMN, ascending=False)
    )
    palette = [PRIMARY_BLUE, TEAL_BLUE, LIGHT_BLUE][: len(grouped)]
    bars = ax.bar(grouped["Admission Type"], grouped[TARGET_COLUMN], color=palette, width=0.55)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f} d",
            (bar.get_x() + bar.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY_TEXT,
            xytext=(0, 4),
            textcoords="offset points",
        )
    ax.set_ylim(0, grouped[TARGET_COLUMN].max() * 1.18)
    _apply_hospital_style(
        ax,
        "Average Length of Stay by Admission Type",
        "Admission Type",
        "Average Stay (Days)",
    )
    fig.tight_layout()
    return fig


def plot_avg_stay_by_diagnosis(df: pd.DataFrame) -> plt.Figure:
    """Plot average Length of Stay grouped by Diagnosis Category."""
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    grouped = (
        df.groupby("Diagnosis Category", as_index=False)[TARGET_COLUMN]
        .mean()
        .sort_values(TARGET_COLUMN, ascending=True)
    )
    bars = ax.barh(grouped["Diagnosis Category"], grouped[TARGET_COLUMN], color=PRIMARY_BLUE, alpha=0.9)
    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width:.2f} d",
            (width, bar.get_y() + bar.get_height() / 2.0),
            ha="left",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=NAVY_TEXT,
            xytext=(5, 0),
            textcoords="offset points",
        )
    ax.set_xlim(0, grouped[TARGET_COLUMN].max() * 1.18)
    _apply_hospital_style(
        ax,
        "Average Length of Stay by Diagnosis Category",
        "Average Stay (Days)",
        "Diagnosis Category",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.55, color=GRID_COLOR)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Plot correlation matrix heatmap for all numeric features and Length of Stay."""
    cols = [c for c in NUMERIC_FEATURES + [TARGET_COLUMN] if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=0.6,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Vitals, Age & Length of Stay)", fontsize=12.5, fontweight="bold", color=NAVY_TEXT, pad=12)
    plt.xticks(rotation=25, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    fig.tight_layout()
    return fig


def plot_outlier_boxplots(df: pd.DataFrame) -> plt.Figure:
    """Plot normalized/individual boxplots for numeric features to inspect outliers."""
    cols = [c for c in NUMERIC_FEATURES + [TARGET_COLUMN] if c in df.columns]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    axes_flat = axes.flatten()

    for idx, col in enumerate(cols):
        sns.boxplot(y=df[col].dropna(), color=LIGHT_BLUE, flierprops={"marker": "o", "markersize": 3, "markerfacecolor": PRIMARY_BLUE}, ax=axes_flat[idx])
        _apply_hospital_style(axes_flat[idx], col, "", "")

    for j in range(len(cols), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Outlier Inspection Boxplots (Numeric Features & Target)", fontsize=13, fontweight="bold", color=NAVY_TEXT, y=1.01)
    fig.tight_layout()
    return fig

