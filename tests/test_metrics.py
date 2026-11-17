"""Unit tests for Time-Series Regression Evaluation Metrics (Acceptance Criteria E06)."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    RegressionMetrics,
    calculate_metrics,
    calculate_multistep_metrics,
    metrics_to_dataframe,
)
from src.utils.errors import ShapeError


def test_metrics_analytical_precision():
    """Verify metrics against exact hand-calculated analytical fixtures."""
    y_true = np.array([100.0, 110.0, 120.0, 130.0])
    y_pred = np.array([102.0, 108.0, 123.0, 128.0])
    y_origin = np.array([98.0, 105.0, 115.0, 135.0])

    # Errors: [-2.0, 2.0, -3.0, 2.0]
    # MAE = (2 + 2 + 3 + 2) / 4 = 2.25
    # MSE = (4 + 4 + 9 + 4) / 4 = 21 / 4 = 5.25
    # RMSE = sqrt(5.25) ~= 2.29128784747792
    # MAPE = (2/100 + 2/110 + 3/120 + 2/130) / 4 * 100
    #      = (0.02 + 0.0181818 + 0.025 + 0.0153846) / 4 * 100 ~= 1.96416%
    # Mean(y_true) = 115.0
    # SS_tot = (-15)^2 + (-5)^2 + 5^2 + 15^2 = 225 + 25 + 25 + 225 = 500
    # SS_res = 21
    # R2 = 1 - 21/500 = 1 - 0.042 = 0.958

    m = calculate_metrics(y_true, y_pred, y_origin=y_origin)

    assert pytest.approx(m.mae, abs=1e-4) == 2.25
    assert pytest.approx(m.rmse, abs=1e-4) == np.sqrt(5.25)
    assert pytest.approx(m.r2, abs=1e-4) == 0.958
    assert pytest.approx(m.mape, abs=1e-2) == 1.96

    # Directional Accuracy:
    # yt - yo = [2, 5, 5, -5] (signs: +, +, +, -)
    # yp - yo = [4, 3, 8, -7] (signs: +, +, +, -)
    # All 4 signs match -> 100%
    assert pytest.approx(m.directional_accuracy, abs=1e-4) == 100.0


def test_metrics_perfect_predictions():
    """Verify perfect predictions yield RMSE=0, MAE=0, MAPE=0, R2=1."""
    y = np.array([50.0, 60.0, 70.0, 80.0])
    m = calculate_metrics(y, y)

    assert m.rmse == 0.0
    assert m.mae == 0.0
    assert m.mape == 0.0
    assert m.r2 == 1.0


def test_metrics_zero_and_near_zero_handling():
    """Verify epsilon protection prevents division-by-zero crash in MAPE."""
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([0.0, 0.0, 0.0])

    m = calculate_metrics(y_true, y_pred)
    assert m.rmse == 0.0
    assert m.mae == 0.0
    assert m.r2 == 1.0
    assert not np.isnan(m.mape)


def test_metrics_shape_mismatch_raises():
    """Verify shape mismatch raises ShapeError."""
    with pytest.raises(ShapeError):
        calculate_metrics([1.0, 2.0], [1.0, 2.0, 3.0])


def test_calculate_multistep_metrics():
    """Verify multi-step breakdown generates per-step and overall metrics."""
    N, H = 20, 5
    y_true = np.random.randn(N, H) + 100.0
    y_pred = y_true + np.random.randn(N, H) * 0.5
    y_origins = np.random.randn(N) + 98.0

    multi_m = calculate_multistep_metrics(y_true, y_pred, y_origins)

    for h in range(1, H + 1):
        assert f"step_{h}" in multi_m
        assert isinstance(multi_m[f"step_{h}"], RegressionMetrics)
        assert multi_m[f"step_{h}"].count == N

    assert "overall" in multi_m
    assert multi_m["overall"].count == N * H

    df = metrics_to_dataframe(multi_m)
    assert len(df) == H + 1
    assert "RMSE ($)" in df.columns
    assert "MAE ($)" in df.columns
    assert "MAPE (%)" in df.columns
    assert "R² Score" in df.columns
