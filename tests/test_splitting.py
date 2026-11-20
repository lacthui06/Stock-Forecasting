import pytest
import pandas as pd
import numpy as np
from datetime import date

from src.datasets.splitting import lock_split, recount_split, assert_no_leak, select_fold
from src.utils.errors import LeakageError, InsufficientSamplesError, ConfigError


def test_fold_cutoff_includes_the_full_trading_date():
    index = pd.date_range("2026-01-01 04:00", "2026-09-03 04:00", freq="B")
    prices = pd.DataFrame({"Close": 200.0}, index=index)
    fold = select_fold(prices, date(2026, 2, 1), date(2026, 8, 31))
    assert fold.index[0].date() == date(2026, 2, 2)
    assert fold.index[-1].date() == date(2026, 8, 31)
    with pytest.raises(InsufficientSamplesError, match="cutoff session"):
        select_fold(prices, date(2026, 2, 1), date(2026, 9, 4))


def test_lock_split_ratios_and_counts():
    # 1000 trading days
    dates = pd.date_range("2020-01-01", periods=1000, freq="B")
    manifest = lock_split(dates, ratios=(0.70, 0.15, 0.15))

    assert manifest.total_count == 1000
    assert manifest.train_count == 700
    assert manifest.val_count == 150
    assert manifest.test_count == 150

    # Boundaries
    assert manifest.train_indices == (0, 700)
    assert manifest.val_indices == (700, 850)
    assert manifest.test_indices == (850, 1000)

    # Dates
    assert manifest.train_dates[0] == "2020-01-01"
    assert pd.to_datetime(manifest.train_dates[1]) < pd.to_datetime(manifest.val_dates[0])
    assert pd.to_datetime(manifest.val_dates[1]) < pd.to_datetime(manifest.test_dates[0])


def test_insufficient_samples_raises_error():
    dates = pd.date_range("2020-01-01", periods=50, freq="B")
    with pytest.raises(InsufficientSamplesError):
        lock_split(dates, min_samples_per_split=65)


def test_invalid_ratio_sum_raises_error():
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    with pytest.raises(ConfigError):
        lock_split(dates, ratios=(0.7, 0.2, 0.2))


def test_assert_no_leak_detection():
    dates = pd.date_range("2020-01-01", periods=1000, freq="B")
    manifest = lock_split(dates)

    # Valid targets inside train [0, 700)
    valid_train_targets = [10, 50, 600, 699]
    assert_no_leak(manifest, valid_train_targets, "train")

    # Leakage: train target crossing into val (index 700)
    leaked_train_targets = [10, 50, 700]
    with pytest.raises(LeakageError, match="Data leakage detected in train split"):
        assert_no_leak(manifest, leaked_train_targets, "train")

    # Leakage: val target crossing into test (index 850)
    leaked_val_targets = [750, 850]
    with pytest.raises(LeakageError, match="Data leakage detected in val split"):
        assert_no_leak(manifest, leaked_val_targets, "val")


def test_recount_split_preserves_dates():
    dates = pd.date_range("2020-01-01", periods=1000, freq="B")
    manifest = lock_split(dates)

    # Simulate dropping 10 rows in train
    filtered_dates = dates.delete([5, 10, 15, 20])
    new_manifest = recount_split(filtered_dates, manifest)

    assert new_manifest.train_dates == manifest.train_dates
    assert new_manifest.val_dates == manifest.val_dates
    assert new_manifest.test_dates == manifest.test_dates
    assert new_manifest.train_count == manifest.train_count - 4
    assert new_manifest.val_count == manifest.val_count
    assert new_manifest.test_count == manifest.test_count
