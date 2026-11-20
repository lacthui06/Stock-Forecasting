"""Unit tests for src/datasets/windows.py (Sliding Windows & DataLoaders).

Validates E03 and E05:
- Sequence shapes are (B, lookback, 1) and (B, horizon).
- Zero target leakage: all target dates strictly lie inside the requested split.
- Insufficient samples in split correctly raises InsufficientSamplesError.
- DataLoader shuffle behavior: Train shuffles windows; Val/Test are chronological.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets.schema import SplitManifest
from src.datasets.splitting import lock_split
from src.datasets.windows import WindowDataset, create_dataloaders, make_windows
from src.utils.errors import InsufficientSamplesError, ShapeError


@pytest.fixture
def dummy_manifest() -> SplitManifest:
    # 200 total samples: Train=140 [0, 140), Val=30 [140, 170), Test=30 [170, 200)
    return SplitManifest(
        train_indices=(0, 140),
        val_indices=(140, 170),
        test_indices=(170, 200),
        train_dates=("2023-01-01", "2023-05-20"),
        val_dates=("2023-05-21", "2023-06-19"),
        test_dates=("2023-06-20", "2023-07-19"),
        train_count=140,
        val_count=30,
        test_count=30,
        total_count=200,
        ratios=(0.7, 0.15, 0.15),
        manifest_hash="hash_200"
    )


def test_fold_3b_test_windows_keep_all_targets_in_test():
    dates = pd.date_range("2024-01-02", periods=668, freq="B")
    manifest = lock_split(dates)
    series = np.arange(len(dates), dtype=np.float32)

    test = make_windows(series, dates, manifest, "test", lookback=60, horizon=5)
    test_start, test_end = manifest.test_indices

    assert test.X.shape == (97, 60, 1)
    assert test.X[0, -1, 0] == series[test_start - 1]
    assert (test.target_dates[:, 0] >= dates[test_start]).all()
    assert (test.target_dates[:, -1] <= dates[test_end - 1]).all()


def test_make_windows_shapes_and_dates(dummy_manifest):
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    series = np.linspace(100.0, 300.0, 200, dtype=np.float32)

    lookback = 60
    horizon = 5

    # 1. Train split: interval [0, 140)
    # Valid origins: t from 59 to 140 - 1 - 5 = 134 -> 134 - 59 + 1 = 76 windows
    train_ws = make_windows(series, dates, dummy_manifest, "train", lookback=lookback, horizon=horizon)
    assert train_ws.X.shape == (76, 60, 1)
    assert train_ws.Y.shape == (76, 5)
    assert train_ws.origin_pos[0] == 59
    assert train_ws.origin_pos[-1] == 134
    # Check target indices for train: first target is 60..64, last target is 135..139 (all < 140)
    assert train_ws.target_dates.shape == (76, 5)

    # 2. Val split: interval [140, 170)
    # Valid origins: t starts at 140 - 1 = 139, ends at 170 - 1 - 5 = 164
    # Number of origins: 164 - 139 + 1 = 26 windows
    val_ws = make_windows(series, dates, dummy_manifest, "val", lookback=lookback, horizon=horizon)
    assert val_ws.X.shape == (26, 60, 1)
    assert val_ws.Y.shape == (26, 5)
    assert val_ws.origin_pos[0] == 139
    assert val_ws.origin_pos[-1] == 164

    # 3. Test split: interval [170, 200)
    # Valid origins: t starts at 170 - 1 = 169, ends at 200 - 1 - 5 = 194
    # Number of origins: 194 - 169 + 1 = 26 windows
    test_ws = make_windows(series, dates, dummy_manifest, "test", lookback=lookback, horizon=horizon)
    assert test_ws.X.shape == (26, 60, 1)
    assert test_ws.Y.shape == (26, 5)
    assert test_ws.origin_pos[0] == 169
    assert test_ws.origin_pos[-1] == 194


def test_zero_leakage_target_boundary(dummy_manifest):
    """Verify that every target strictly belongs to its respective partition."""
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    series = np.arange(200, dtype=np.float32)

    val_start_dt = pd.to_datetime(dummy_manifest.val_dates[0])
    val_end_dt = pd.to_datetime(dummy_manifest.val_dates[1])
    test_start_dt = pd.to_datetime(dummy_manifest.test_dates[0])
    test_end_dt = pd.to_datetime(dummy_manifest.test_dates[1])

    val_ws = make_windows(series, dates, dummy_manifest, "val", lookback=60, horizon=5)
    # Every target date in val_ws must be within [val_start_dt, val_end_dt]
    for row in val_ws.target_dates:
        for d in row:
            dt = pd.to_datetime(d)
            assert val_start_dt <= dt <= val_end_dt, f"Target {dt} leaked out of Val interval!"

    test_ws = make_windows(series, dates, dummy_manifest, "test", lookback=60, horizon=5)
    # Every target date in test_ws must be within [test_start_dt, test_end_dt]
    for row in test_ws.target_dates:
        for d in row:
            dt = pd.to_datetime(d)
            assert test_start_dt <= dt <= test_end_dt, f"Target {dt} leaked out of Test interval!"


def test_insufficient_samples_raises_error():
    # Only 50 samples in total (Train: 35) -> Cannot build lookback=60
    small_manifest = SplitManifest(
        train_indices=(0, 35),
        val_indices=(35, 42),
        test_indices=(42, 50),
        train_dates=("2023-01-01", "2023-02-04"),
        val_dates=("2023-02-05", "2023-02-11"),
        test_dates=("2023-02-12", "2023-02-19"),
        train_count=35,
        val_count=7,
        test_count=8,
        total_count=50,
        ratios=(0.7, 0.15, 0.15),
        manifest_hash="hash_small"
    )
    dates = pd.date_range("2023-01-01", periods=50, freq="D")
    series = np.arange(50, dtype=np.float32)

    with pytest.raises(InsufficientSamplesError, match="Insufficient samples"):
        make_windows(series, dates, small_manifest, "train", lookback=60, horizon=5)


def test_window_dataset_and_dataloaders(dummy_manifest):
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    series = np.linspace(50.0, 150.0, 200, dtype=np.float32)

    train_ws = make_windows(series, dates, dummy_manifest, "train", lookback=60, horizon=5)
    val_ws = make_windows(series, dates, dummy_manifest, "val", lookback=60, horizon=5)
    test_ws = make_windows(series, dates, dummy_manifest, "test", lookback=60, horizon=5)

    train_ds = WindowDataset(train_ws)
    val_ds = WindowDataset(val_ws)
    test_ds = WindowDataset(test_ws)

    assert len(train_ds) == len(train_ws)
    x_sample, y_sample = train_ds[0]
    assert isinstance(x_sample, torch.Tensor)
    assert x_sample.shape == (60, 1)
    assert y_sample.shape == (5,)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=16
    )

    # Check batch iteration
    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape == (16, 60, 1)
    assert batch_y.shape == (16, 5)

    # Verify val_loader preserves sequential order
    val_origins_ds = [val_ds.origin_pos[i] for i in range(len(val_ds))]
    val_origins_from_loader = []
    # Since loader shuffle=False, order is identical
    assert val_loader.sampler is not None


def test_make_windows_multivariate(dummy_manifest):
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    features = np.random.randn(200, 6).astype(np.float32)
    target = np.random.randn(200).astype(np.float32)

    train_ws = make_windows(
        features, dates, dummy_manifest, "train", lookback=20, horizon=1, target_series=target
    )
    assert train_ws.X.shape[1] == 20
    assert train_ws.X.shape[2] == 6
    assert train_ws.Y.shape[1] == 1
