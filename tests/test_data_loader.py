import pandas as pd
import pytest

from data_loader import clean_data, load_data, validate_required_columns


def test_load_data_reads_csv(sample_csv_path):
    df = load_data(sample_csv_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (12, 17)
    assert "value_eur" in df.columns


def test_validate_required_columns_reports_missing_column(sample_csv_path):
    df = load_data(sample_csv_path).drop(columns=["overall"])

    with pytest.raises(ValueError, match="overall"):
        validate_required_columns(df)


def test_clean_data_removes_invalid_targets_and_goalkeepers(sample_csv_path):
    cleaned = clean_data(load_data(sample_csv_path))

    assert len(cleaned) == 10
    assert (cleaned["value_eur"] > 0).all()
    assert not cleaned["player_positions"].str.contains("GK").any()


def test_clean_data_derives_first_main_position(sample_csv_path):
    cleaned = clean_data(load_data(sample_csv_path))

    player_a = cleaned.loc[cleaned["short_name"] == "Player A"].iloc[0]
    player_c = cleaned.loc[cleaned["short_name"] == "Player C"].iloc[0]
    assert player_a["main_position"] == "ST"
    assert player_c["main_position"] == "RW"
