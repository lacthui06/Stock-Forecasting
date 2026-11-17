"""Unit tests for src/datasets/scaling.py (Train-only Scaling).

Validates E03:
- Scaler is fitted exclusively on train.
- Extreme values in val/test do not influence scaler parameters.
- Preserves input shapes and exact inverse transformation.
- Serializes and deserializes to/from JSON deterministically.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.datasets.scaling import ScalerState, fit_scaler
from src.datasets.schema import SplitManifest
from src.utils.errors import DataQualityError, LeakageError


@pytest.fixture
def dummy_split_manifest() -> SplitManifest:
    return SplitManifest(
        train_indices=(0, 70),
        val_indices=(70, 85),
        test_indices=(85, 100),
        train_dates=("2023-01-01", "2023-03-11"),
        val_dates=("2023-03-12", "2023-03-26"),
        test_dates=("2023-03-27", "2023-04-10"),
        train_count=70,
        val_count=15,
        test_count=15,
        total_count=100,
        ratios=(0.7, 0.15, 0.15),
        manifest_hash="dummy_hash"
    )


def test_fit_scaler_train_only(dummy_split_manifest):
    dates = pd.date_range("2023-01-01", periods=70, freq="D")
    prices = np.linspace(10.0, 50.0, 70)

    scaler = fit_scaler(prices, dates, dummy_split_manifest)

    assert scaler.data_min_ == 10.0
    assert scaler.data_max_ == 50.0
    assert scaler.n_train == 70
    assert scaler.fit_range == ("2023-01-01", "2023-03-11")

    # Transform
    scaled = scaler.transform(prices)
    assert np.isclose(scaled[0], 0.0)
    assert np.isclose(scaled[-1], 1.0)
    assert scaled.dtype == np.float32


def test_inverse_transform_preserves_shape_and_values(dummy_split_manifest):
    dates = pd.date_range("2023-01-01", periods=70, freq="D")
    prices = np.linspace(20.0, 100.0, 70)
    scaler = fit_scaler(prices, dates, dummy_split_manifest)

    # Test 3D shape (B, L, 1)
    x_3d = np.random.uniform(20.0, 100.0, size=(16, 60, 1)).astype(np.float32)
    x_3d_scaled = scaler.transform(x_3d)
    assert x_3d_scaled.shape == (16, 60, 1)
    x_3d_inv = scaler.inverse_transform(x_3d_scaled)
    assert np.allclose(x_3d, x_3d_inv, atol=1e-5)

    # Test 2D shape (B, H)
    y_2d = np.random.uniform(20.0, 100.0, size=(16, 5)).astype(np.float32)
    y_2d_scaled = scaler.transform(y_2d)
    assert y_2d_scaled.shape == (16, 5)
    y_2d_inv = scaler.inverse_transform(y_2d_scaled)
    assert np.allclose(y_2d, y_2d_inv, atol=1e-5)

    # Test 1D shape (B,)
    y_1d = np.array([25.0, 50.0, 75.0], dtype=np.float32)
    y_1d_scaled = scaler.transform(y_1d)
    assert y_1d_scaled.shape == (3,)
    y_1d_inv = scaler.inverse_transform(y_1d_scaled)
    assert np.allclose(y_1d, y_1d_inv, atol=1e-5)


def test_scaler_leakage_detection_raises_error(dummy_split_manifest):
    # Pass dates that spill into validation set (beyond 2023-03-11)
    dates_with_leak = pd.date_range("2023-01-01", "2023-03-15", freq="D")
    prices = np.linspace(10.0, 50.0, len(dates_with_leak))

    with pytest.raises(LeakageError, match="Data leakage detected"):
        fit_scaler(prices, dates_with_leak, dummy_split_manifest)


def test_constant_price_raises_data_quality_error(dummy_split_manifest):
    dates = pd.date_range("2023-01-01", periods=70, freq="D")
    constant_prices = np.full(70, 42.0)

    with pytest.raises(DataQualityError, match="Constant price series detected"):
        fit_scaler(constant_prices, dates, dummy_split_manifest)


def test_fixture_val_test_extreme_does_not_affect_train_scaler(dummy_split_manifest):
    """Acceptance criteria E03: Fixture with extreme val/test does not alter scaler."""
    train_dates = pd.date_range("2023-01-01", periods=70, freq="D")
    train_prices = np.linspace(100.0, 200.0, 70)

    scaler = fit_scaler(train_prices, train_dates, dummy_split_manifest)

    # Extreme val/test values (e.g. price drops to 1.0 or skyrockets to 9000.0)
    extreme_val_prices = np.array([1.0, 5000.0, 9000.0], dtype=np.float32)
    extreme_scaled = scaler.transform(extreme_val_prices)

    # Scaler min and max should remain exactly the train bounds
    assert scaler.data_min_ == 100.0
    assert scaler.data_max_ == 200.0

    # Values are properly mapped outside [0, 1] without clipping
    assert extreme_scaled[0] < 0.0      # 1.0 < 100.0
    assert extreme_scaled[2] > 1.0      # 9000.0 > 200.0


def test_scaler_serialization_roundtrip(tmp_path: Path, dummy_split_manifest):
    dates = pd.date_range("2023-01-01", periods=70, freq="D")
    prices = np.linspace(50.0, 150.0, 70)
    scaler = fit_scaler(prices, dates, dummy_split_manifest)

    out_file = tmp_path / "scaler.json"
    scaler.to_json(out_file)
    assert out_file.exists()

    loaded = ScalerState.from_json(out_file)
    assert loaded.min_ == scaler.min_
    assert loaded.scale_ == scaler.scale_
    assert loaded.data_min_ == scaler.data_min_
    assert loaded.data_max_ == scaler.data_max_
    assert loaded.n_train == scaler.n_train
    assert loaded.fit_range == scaler.fit_range
