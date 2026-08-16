"""Data loading, basic inspection, cleaning, and feature preparation."""

import pandas as pd

from config import NUMERIC_FEATURES, RAW_CATEGORICAL_FEATURES, TARGET
from utils import print_section


def load_data(data_path):
    """Read the player CSV dataset."""
    return pd.read_csv(data_path)


def print_basic_info(df):
    """Print dataset size, field names, and missing-value statistics."""
    print_section("Basic Data Information")
    print(f"Original data shape: {df.shape}")
    print("\nField names:")
    print(list(df.columns))
    print("\nMissing values by field:")
    print(df.isnull().sum().sort_values(ascending=False))


def validate_required_columns(df):
    """Fail early if any required column is missing."""
    required_columns = NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES + [TARGET]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in dataset: {missing_columns}")


def clean_data(df):
    """Remove invalid target values and goalkeepers, then derive main_position."""
    validate_required_columns(df)

    cleaned = df.dropna(subset=[TARGET]).copy()
    cleaned = cleaned[cleaned[TARGET] > 0].copy()

    # Goalkeepers use a different rating system and have missing outfield attributes.
    cleaned = cleaned[~cleaned["player_positions"].fillna("").str.contains("GK")].copy()

    # Keep only the first listed position, for example "ST, LW" -> "ST".
    cleaned["main_position"] = (
        cleaned["player_positions"]
        .fillna("Unknown")
        .astype(str)
        .str.split(",")
        .str[0]
        .str.strip()
    )

    print_section("Cleaned Data Information")
    print(f"Cleaned data shape: {cleaned.shape}")
    return cleaned


def load_and_clean_data(data_path):
    """Load data, print basic information, and apply experiment cleaning rules."""
    df = load_data(data_path)
    print_basic_info(df)
    return clean_data(df)
