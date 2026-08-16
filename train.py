"""Training, prediction, and model persistence helpers."""

import os

import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import RANDOM_STATE, RESULTS_DIR, TEST_SIZE
from preprocessing import build_preprocessor


def split_train_test(X, y_log):
    """Split data with the same reproducible rule used in the original experiment."""
    return train_test_split(
        X,
        y_log,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


def train_and_predict_models(models, X_train, X_test, y_train):
    """Train every model and return fitted pipelines plus log-scale predictions."""
    trained_pipelines = {}
    predictions = {}

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions[model_name] = pipeline.predict(X_test)
        trained_pipelines[model_name] = pipeline

    return trained_pipelines, predictions


def save_best_model(best_pipeline):
    """Persist the best trained pipeline for future single-player prediction."""
    model_path = os.path.join(RESULTS_DIR, "best_model.pkl")
    joblib.dump(best_pipeline, model_path)
    return model_path
