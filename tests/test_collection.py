import pytest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np

from src.datasets.collection import collect_snapshot, load_snapshot
from src.datasets.schema import Snapshot
from src.utils.config import DataConfig
from src.utils.errors import DataQualityError, DataSourceError


def test_collect_snapshot_offline_and_cache(monkeypatch):
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    mock_df = pd.DataFrame({
        "Open": np.linspace(100, 150, 100),
        "High": np.linspace(105, 155, 100),
        "Low": np.linspace(95, 145, 100),
        "Close": np.linspace(102, 152, 100),
        "Volume": np.full(100, 1000000)
    }, index=dates)

    # Mock yfinance Ticker
    class MockTicker:
        def __init__(self, ticker):
            pass
        def history(self, **kwargs):
            return mock_df

    monkeypatch.setattr("yfinance.Ticker", MockTicker)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = DataConfig(ticker="NVDA", period="5y")
        # 1. First collection -> downloaded (not from cache)
        df1, meta1 = collect_snapshot(cfg, root=tmpdir, allow_cache=True)
        assert len(df1) == 100
        assert meta1.from_cache is False
        assert Path(meta1.path).exists()

        # 2. Second collection -> hits cache
        df2, meta2 = collect_snapshot(cfg, root=tmpdir, allow_cache=True)
        assert len(df2) == 100
        assert meta2.from_cache is True
        assert meta2.checksum_sha256 == meta1.checksum_sha256

        # 3. Load snapshot directly
        df3, meta3 = load_snapshot(meta1.snapshot_id, root=tmpdir)
        assert len(df3) == 100
        assert meta3.checksum_sha256 == meta1.checksum_sha256

        # 4. Tamper with file to verify checksum integrity check
        csv_path = Path(meta1.path)
        with open(csv_path, "a", encoding="utf-8") as f:
            f.write("2099-01-01,999,999,999,999,999\n")

        with pytest.raises(DataQualityError, match="Snapshot integrity violation"):
            load_snapshot(meta1.snapshot_id, root=tmpdir)
