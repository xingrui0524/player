"""Error analysis for the best model on the held-out test set."""

import os

import numpy as np
import pandas as pd

from config import RESULTS_DIR, TARGET


def _build_age_group(age_series):
    """Convert ages into readable age groups for grouped error analysis."""
    bins = [0, 20, 25, 30, 35, 100]
    labels = ["<=20", "21-25", "26-30", "31-35", "36+"]
    return pd.cut(age_series, bins=bins, labels=labels, right=True)


def run_error_analysis(df, X_test, y_true_real, y_pred_real):
    """Save sample-level, top-error, position-level, and age-group error tables."""
    test_players = df.loc[X_test.index].copy()
    prediction_errors = pd.DataFrame(
        {
            "short_name": test_players.get("short_name", pd.Series(index=test_players.index)),
            "main_position": test_players["main_position"],
            "age": test_players["age"],
            "overall": test_players["overall"],
            "potential": test_players["potential"],
            "actual_value_eur": y_true_real,
            "predicted_value_eur": y_pred_real,
        },
        index=test_players.index,
    )
    prediction_errors["absolute_error"] = (
        prediction_errors["actual_value_eur"] - prediction_errors["predicted_value_eur"]
    ).abs()
    prediction_errors["relative_error"] = np.where(
        prediction_errors["actual_value_eur"] > 0,
        prediction_errors["absolute_error"] / prediction_errors["actual_value_eur"],
        np.nan,
    )
    prediction_errors = prediction_errors.sort_values("absolute_error", ascending=False)

    errors_path = os.path.join(RESULTS_DIR, "prediction_errors.csv")
    top_errors_path = os.path.join(RESULTS_DIR, "top_error_players.csv")
    position_path = os.path.join(RESULTS_DIR, "error_by_position.csv")
    age_group_path = os.path.join(RESULTS_DIR, "error_by_age_group.csv")

    prediction_errors.to_csv(errors_path, index=False, encoding="utf-8-sig")
    prediction_errors.head(20).to_csv(top_errors_path, index=False, encoding="utf-8-sig")

    error_by_position = (
        prediction_errors.groupby("main_position")
        .agg(
            sample_count=("absolute_error", "size"),
            mean_absolute_error=("absolute_error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            mean_relative_error=("relative_error", "mean"),
        )
        .reset_index()
        .sort_values("mean_absolute_error", ascending=False)
    )
    error_by_position.to_csv(position_path, index=False, encoding="utf-8-sig")

    prediction_errors["age_group"] = _build_age_group(prediction_errors["age"])
    error_by_age_group = (
        prediction_errors.groupby("age_group", observed=False)
        .agg(
            sample_count=("absolute_error", "size"),
            mean_absolute_error=("absolute_error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            mean_relative_error=("relative_error", "mean"),
        )
        .reset_index()
    )
    error_by_age_group.to_csv(age_group_path, index=False, encoding="utf-8-sig")

    return {
        "prediction_errors": errors_path,
        "top_error_players": top_errors_path,
        "error_by_position": position_path,
        "error_by_age_group": age_group_path,
    }
