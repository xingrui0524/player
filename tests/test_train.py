import numpy as np
from sklearn.linear_model import LinearRegression

from train import split_train_test, train_and_predict_models


def test_split_train_test_is_reproducible(modeling_data):
    X, y_log = modeling_data

    split_a = split_train_test(X, y_log)
    split_b = split_train_test(X, y_log)

    X_train_a, X_test_a, y_train_a, y_test_a = split_a
    X_train_b, X_test_b, y_train_b, y_test_b = split_b
    assert X_train_a.index.tolist() == X_train_b.index.tolist()
    assert X_test_a.index.tolist() == X_test_b.index.tolist()
    assert y_train_a.index.tolist() == y_train_b.index.tolist()
    assert y_test_a.index.tolist() == y_test_b.index.tolist()
    assert len(X_train_a) + len(X_test_a) == len(X)


def test_linear_model_pipeline_can_train_and_predict(modeling_data):
    X, y_log = modeling_data
    X_train, X_test, y_train, _ = split_train_test(X, y_log)

    fitted, predictions = train_and_predict_models(
        {"Linear Regression": LinearRegression()},
        X_train,
        X_test,
        y_train,
    )

    assert "Linear Regression" in fitted
    assert len(predictions["Linear Regression"]) == len(X_test)
    assert np.isfinite(predictions["Linear Regression"]).all()
