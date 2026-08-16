"""Visualization functions for exploratory analysis and model results."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR, TARGET


def _save_current_plot(path):
    """Apply common layout settings, save, and close the active figure."""
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_exploratory_analysis(df):
    """Generate EDA charts that help describe the dataset in the report."""
    paths = {}

    paths["value_distribution"] = os.path.join(RESULTS_DIR, "value_distribution.png")
    plt.figure(figsize=(8, 5))
    plt.hist(df[TARGET], bins=50, color="#4C78A8", edgecolor="white")
    plt.title("Player Market Value Distribution")
    plt.xlabel("Value (EUR)")
    plt.ylabel("Count")
    _save_current_plot(paths["value_distribution"])

    paths["log_value_distribution"] = os.path.join(RESULTS_DIR, "log_value_distribution.png")
    plt.figure(figsize=(8, 5))
    plt.hist(np.log1p(df[TARGET]), bins=50, color="#72B7B2", edgecolor="white")
    plt.title("Log Market Value Distribution")
    plt.xlabel("log1p(Value)")
    plt.ylabel("Count")
    _save_current_plot(paths["log_value_distribution"])

    paths["age_distribution"] = os.path.join(RESULTS_DIR, "age_distribution.png")
    plt.figure(figsize=(8, 5))
    plt.hist(df["age"], bins=25, color="#F58518", edgecolor="white")
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Count")
    _save_current_plot(paths["age_distribution"])

    scatter_specs = [
        ("overall", "overall_vs_value.png", "Overall Rating vs Market Value", "Overall"),
        ("potential", "potential_vs_value.png", "Potential Rating vs Market Value", "Potential"),
        ("wage_eur", "wage_vs_value.png", "Wage vs Market Value", "Wage (EUR)"),
    ]
    for column, file_name, title, xlabel in scatter_specs:
        path_key = file_name.replace(".png", "")
        paths[path_key] = os.path.join(RESULTS_DIR, file_name)
        plt.figure(figsize=(8, 5))
        plt.scatter(df[column], df[TARGET], alpha=0.25, s=12, color="#54A24B")
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Value (EUR)")
        _save_current_plot(paths[path_key])

    paths["position_avg_value"] = os.path.join(RESULTS_DIR, "position_avg_value.png")
    position_values = (
        df.groupby("main_position")[TARGET]
        .mean()
        .sort_values(ascending=False)
    )
    plt.figure(figsize=(10, 5))
    plt.bar(position_values.index, position_values.values, color="#B279A2")
    plt.title("Average Market Value by Main Position")
    plt.xlabel("Main Position")
    plt.ylabel("Average Value (EUR)")
    plt.xticks(rotation=45, ha="right")
    _save_current_plot(paths["position_avg_value"])

    return paths


def plot_model_comparison(results_df):
    """Save R2 and MAE comparison charts."""
    r2_path = os.path.join(RESULTS_DIR, "r2_comparison.png")
    mae_path = os.path.join(RESULTS_DIR, "mae_comparison.png")

    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["R2"], color="#4C78A8")
    plt.title("Model R2 Comparison")
    plt.xlabel("Model")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=20, ha="right")
    _save_current_plot(r2_path)

    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["MAE"], color="#F58518")
    plt.title("Model MAE Comparison")
    plt.xlabel("Model")
    plt.ylabel("MAE")
    plt.xticks(rotation=20, ha="right")
    _save_current_plot(mae_path)

    return r2_path, mae_path


def plot_actual_vs_predicted(y_true, y_pred, best_model_name):
    """Save the actual-vs-predicted scatter plot for the best model."""
    plot_path = os.path.join(RESULTS_DIR, "actual_vs_predicted.png")

    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.35, s=12, color="#54A24B")
    limit = max(y_true.max(), y_pred.max())
    plt.plot([0, limit], [0, limit], color="#E45756", linestyle="--", linewidth=2)
    plt.title(f"Actual vs Predicted Values ({best_model_name})")
    plt.xlabel("Actual Value (EUR)")
    plt.ylabel("Predicted Value (EUR)")
    _save_current_plot(plot_path)

    return plot_path


def plot_feature_importance(best_pipeline):
    """Save top 15 feature importances if the best model exposes them."""
    model = best_pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return None

    preprocessor = best_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_

    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
        .sort_values("Importance", ascending=True)
    )

    plot_path = os.path.join(RESULTS_DIR, "feature_importance.png")
    plt.figure(figsize=(9, 6))
    plt.barh(importance_df["Feature"], importance_df["Importance"], color="#72B7B2")
    plt.title("Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    _save_current_plot(plot_path)

    return plot_path
