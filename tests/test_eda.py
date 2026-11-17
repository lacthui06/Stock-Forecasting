"""Unit tests for src/datasets/eda.py (EDA & Stationarity Testing)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.datasets.eda import acf_pacf_report, adf_report, kpss_report, run_eda
from src.datasets.schema import SplitManifest


@pytest.fixture
def dummy_manifest() -> SplitManifest:
    return SplitManifest(
        train_indices=(0, 100),
        val_indices=(100, 120),
        test_indices=(120, 140),
        train_dates=("2023-01-01", "2023-04-10"),
        val_dates=("2023-04-11", "2023-04-30"),
        test_dates=("2023-05-01", "2023-05-20"),
        train_count=100,
        val_count=20,
        test_count=20,
        total_count=140,
        ratios=(0.7, 0.15, 0.15),
        manifest_hash="hash_eda_test"
    )


def test_adf_and_kpss_tests():
    # 1. Random walk (non-stationary price)
    np.random.seed(42)
    rw = np.cumsum(np.random.randn(200)) + 100.0
    adf_res = adf_report(rw)
    assert not adf_res.is_stationary  # Random walk should fail stationarity (p > 0.05)
    assert adf_res.test_statistic is not None
    assert "5%" in adf_res.critical_values

    # 2. Stationary white noise (returns or diffs)
    wn = np.random.randn(200)
    adf_wn = adf_report(wn)
    assert adf_wn.is_stationary  # White noise is stationary (p < 0.05)
    assert adf_wn.p_value < 0.05

    kpss_wn = kpss_report(wn)
    assert kpss_wn.is_stationary  # In KPSS, p >= 0.05 means stationary


def test_acf_pacf_computation():
    data = np.sin(np.linspace(0, 20, 150)) + np.random.randn(150) * 0.1
    autocorr = acf_pacf_report(data, nlags=20)

    assert len(autocorr.lags) == 21  # 0 to 20
    assert np.isclose(autocorr.acf_values[0], 1.0)
    assert np.isclose(autocorr.pacf_values[0], 1.0)


def test_run_eda_train_only_and_visualizations(tmp_path: Path, dummy_manifest):
    dates = pd.date_range("2023-01-01", periods=140, freq="D")
    np.random.seed(42)
    prices = np.cumsum(np.random.randn(140)) + 100.0

    df = pd.DataFrame({
        "Open": prices,
        "High": prices + 2.0,
        "Low": prices - 2.0,
        "Close": prices,
        "Volume": np.full(140, 10000)
    }, index=dates)

    out_dir = tmp_path / "eda_outputs"
    report = run_eda(df, dummy_manifest, output_dir=out_dir, target_col="Close")

    # Verify report is derived strictly from 100 train samples
    assert report.n_train == 100
    assert report.train_dates == ("2023-01-01", "2023-04-10")
    assert report.original_adf is not None
    assert report.diff1_adf is not None
    assert "mean" in report.descriptive_stats

    # Verify high-res figures generated in out_dir
    assert (out_dir / "eda_train_series_and_diff.png").exists()
    assert (out_dir / "eda_acf_pacf.png").exists()
    assert (out_dir / "eda_distribution.png").exists()
    assert (out_dir / "eda_summary.json").exists()
