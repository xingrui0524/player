import numpy as np

import evaluate
from evaluate import evaluate_predictions, save_model_results


def test_evaluate_predictions_restores_euro_values():
    y_true_eur = np.array([1000.0, 2000.0])
    y_pred_eur = np.array([1100.0, 1800.0])

    mae, rmse, r2, restored_true, restored_pred = evaluate_predictions(
        np.log1p(y_true_eur),
        np.log1p(y_pred_eur),
    )

    assert np.allclose(restored_true, y_true_eur)
    assert np.allclose(restored_pred, y_pred_eur)
    assert np.isclose(mae, 150.0)
    assert np.isclose(rmse, np.sqrt(25000.0))
    assert np.isclose(r2, 0.9)


def test_save_model_results_sorts_by_r2_and_writes_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "RESULTS_DIR", str(tmp_path))
    results = [
        {"Model": "Model A", "MAE": 200.0, "RMSE": 300.0, "R2": 0.70},
        {"Model": "Model B", "MAE": 150.0, "RMSE": 250.0, "R2": 0.85},
    ]

    results_df, results_path = save_model_results(results)

    assert results_df.iloc[0]["Model"] == "Model B"
    assert tmp_path.joinpath("model_results.csv").is_file()
    assert results_path == str(tmp_path / "model_results.csv")
