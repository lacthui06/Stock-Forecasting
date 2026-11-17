import pytest
import pandas as pd
import numpy as np

from src.datasets.validation import validate_prices
from src.utils.config import DataConfig
from src.utils.errors import SchemaMismatchError


@pytest.fixture
def clean_prices_df():
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    return pd.DataFrame({
        "Open": np.linspace(100, 150, 100),
        "High": np.linspace(105, 155, 100),
        "Low": np.linspace(95, 145, 100),
        "Close": np.linspace(102, 152, 100),
        "Volume": np.full(100, 1000000)
    }, index=dates)


def test_clean_dataset_passes_validation(clean_prices_df):
    cfg = DataConfig(ticker="NVDA")
    report = validate_prices(clean_prices_df, cfg)
    assert report.is_clean is True
    assert report.summary["error_count"] == 0
    assert report.summary["total_rows"] == 100


def test_missing_required_columns_raises_schema_mismatch(clean_prices_df):
    df_missing = clean_prices_df.drop(columns=["Volume"])
    cfg = DataConfig(ticker="NVDA")
    with pytest.raises(SchemaMismatchError):
        validate_prices(df_missing, cfg)


def test_negative_volume_and_zero_close_flagged(clean_prices_df):
    df_dirty = clean_prices_df.copy()
    df_dirty.iloc[5, df_dirty.columns.get_loc("Close")] = 0.0  # Invalid Close <= 0
    df_dirty.iloc[10, df_dirty.columns.get_loc("Volume")] = -500  # Invalid Volume < 0

    cfg = DataConfig(ticker="NVDA")
    report = validate_prices(df_dirty, cfg)
    assert report.is_clean is False
    assert report.summary["error_count"] >= 2
    checks = report.issues["check"].tolist()
    assert "non_positive_close" in checks
    assert "negative_volume" in checks


def test_ohlc_logic_violation_flagged(clean_prices_df):
    df_dirty = clean_prices_df.copy()
    # High lower than Open/Close
    df_dirty.iloc[3, df_dirty.columns.get_loc("High")] = 90.0

    cfg = DataConfig(ticker="NVDA")
    report = validate_prices(df_dirty, cfg)
    assert report.is_clean is False
    checks = report.issues["check"].tolist()
    assert "ohlc_logic_violation" in checks
