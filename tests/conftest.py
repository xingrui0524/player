from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_csv_path():
    return PROJECT_ROOT / "test_data" / "sample_players.csv"


@pytest.fixture
def cleaned_sample(sample_csv_path):
    from data_loader import load_data, clean_data

    return clean_data(load_data(sample_csv_path))


@pytest.fixture
def modeling_data(cleaned_sample):
    from config import ALL_FEATURES, TARGET

    X = cleaned_sample[ALL_FEATURES].copy()
    y_log = np.log1p(cleaned_sample[TARGET])
    return X, y_log
