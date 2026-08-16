"""Main entry point for the football player market value prediction experiment."""

import numpy as np

from analysis import run_error_analysis
from config import ALL_FEATURES, DATA_PATH, TARGET
from data_loader import load_and_clean_data
from evaluate import evaluate_predictions, run_cross_validation, save_model_results
from models import get_models
from train import save_best_model, split_train_test, train_and_predict_models
from utils import configure_runtime, ensure_results_dir, print_section
from visualize import (
    plot_actual_vs_predicted,
    plot_exploratory_analysis,
    plot_feature_importance,
    plot_model_comparison,
)


def main():
    configure_runtime()
    ensure_results_dir()

    df = load_and_clean_data(DATA_PATH)

    print("\nFeatures used:")
    print(f"All features: {ALL_FEATURES}")

    # Exploratory plots use the cleaned dataset so the analysis matches modeling data.
    eda_paths = plot_exploratory_analysis(df)

    X = df[ALL_FEATURES].copy()
    y_log = np.log1p(df[TARGET])

    X_train, X_test, y_train, y_test = split_train_test(X, y_log)
    models = get_models()

    cv_df, cv_path = run_cross_validation(models, X, y_log)

    print_section("Model Evaluation")
    trained_pipelines, log_predictions = train_and_predict_models(
        models,
        X_train,
        X_test,
        y_train,
    )

    results = []
    real_predictions = {}
    for model_name, y_pred_log in log_predictions.items():
        mae, rmse, r2, y_true_real, y_pred_real = evaluate_predictions(y_test, y_pred_log)
        results.append(
            {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            }
        )
        real_predictions[model_name] = (y_true_real, y_pred_real)
        print(f"{model_name}: MAE={mae:,.2f}, RMSE={rmse:,.2f}, R2={r2:.4f}")

    results_df, results_path = save_model_results(results)
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = trained_pipelines[best_model_name]
    y_true_best, y_pred_best = real_predictions[best_model_name]

    r2_path, mae_path = plot_model_comparison(results_df)
    actual_pred_path = plot_actual_vs_predicted(y_true_best, y_pred_best, best_model_name)
    importance_path = plot_feature_importance(best_pipeline)
    error_paths = run_error_analysis(df, X_test, y_true_best, y_pred_best)
    best_model_path = save_best_model(best_pipeline)

    print_section("Best Model and Saved Files")
    print(f"Best model: {best_model_name}")
    print(f"Model results saved to: {results_path}")
    print(f"Cross validation results saved to: {cv_path}")
    print(f"Best model pipeline saved to: {best_model_path}")
    print(f"R2 comparison chart saved to: {r2_path}")
    print(f"MAE comparison chart saved to: {mae_path}")
    print(f"Actual vs predicted chart saved to: {actual_pred_path}")
    if importance_path:
        print(f"Feature importance chart saved to: {importance_path}")
    else:
        print("Best model does not provide feature importances; feature importance chart was skipped.")

    print("\nExploratory analysis files:")
    for path in eda_paths.values():
        print(path)

    print("\nError analysis files:")
    for path in error_paths.values():
        print(path)

    print("\nCross validation summary:")
    print(cv_df)


if __name__ == "__main__":
    main()
