"""Evaluation metrics and result table saving."""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from config import CV_FOLDS, RANDOM_STATE, RESULTS_DIR
from preprocessing import build_preprocessor
from sklearn.pipeline import Pipeline


def evaluate_predictions(y_true_log, y_pred_log):
    """Evaluate predictions after converting log market values back to euros."""
    y_true = np.expm1(y_true_log)
    y_pred = np.maximum(np.expm1(y_pred_log), 0)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2, y_true, y_pred


def real_value_r2_score(y_true_log, y_pred_log):
    """R2 scorer that evaluates on restored euro values instead of log values."""
    y_true = np.expm1(y_true_log)
    y_pred = np.maximum(np.expm1(y_pred_log), 0)
    return r2_score(y_true, y_pred)


def save_model_results(results):
    """Save the model metric comparison table."""
    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    results_path = os.path.join(RESULTS_DIR, "model_results.csv")
    results_df.to_csv(results_path, index=False, encoding="utf-8-sig")
    return results_df, results_path


def run_cross_validation(models, X, y_log):
    """Run 5-fold cross validation for every available model."""
    scorer = make_scorer(real_value_r2_score)
    kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results = []

    print("\n" + "=" * 70)
    print("Cross Validation")
    print("=" * 70)

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", model),
            ]
        )
        scores = cross_val_score(
            pipeline,
            X,
            y_log,
            cv=kfold,
            scoring=scorer,
            n_jobs=None,
        )
        cv_results.append(
            {
                "Model": model_name,
                "Mean_R2": scores.mean(),
                "Std_R2": scores.std(),
            }
        )
        print(f"{model_name}: Mean R2={scores.mean():.4f}, Std={scores.std():.4f}")

    cv_df = pd.DataFrame(cv_results).sort_values("Mean_R2", ascending=False)
    cv_path = os.path.join(RESULTS_DIR, "cross_validation_results.csv")
    cv_df.to_csv(cv_path, index=False, encoding="utf-8-sig")
    return cv_df, cv_path
