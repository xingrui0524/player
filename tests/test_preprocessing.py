import numpy as np

from preprocessing import build_preprocessor


def test_preprocessor_handles_missing_values_and_categories(modeling_data):
    X, _ = modeling_data
    transformed = build_preprocessor().fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > X.shape[1]
    assert np.isfinite(transformed).all()
