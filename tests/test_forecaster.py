"""Unit tests for forecaster, prediction table, and cohort alignment (Acceptance Criteria E05, E09)."""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets.scaling import ScalerState
from src.datasets.windows import WindowSet
from src.models.baselines import LinearRegressionBaseline
from src.models.lstm import LSTMForecaster
from src.predict.alignment import assert_common_cohort, build_prediction_table
from src.predict.forecaster import ForecastResult, evaluate_model, predict_window_set
from src.utils.errors import ShapeError


def create_dummy_window_set(N=10, L=60, H=5, split="val"):
    """Helper to generate a valid WindowSet fixture."""
    base_date = datetime(2025, 1, 1)
    dates = [base_date + timedelta(days=i) for i in range(N)]
    origin_dates = pd.DatetimeIndex(dates)

    target_dates = np.empty((N, H), dtype=object)
    for i in range(N):
        for h in range(H):
            target_dates[i, h] = pd.Timestamp(dates[i] + timedelta(days=h + 1))

    X = np.random.uniform(0.1, 0.9, size=(N, L, 1)).astype(np.float32)
    Y = np.random.uniform(0.1, 0.9, size=(N, H)).astype(np.float32)
    origin_pos = np.arange(N, dtype=np.int64)

    return WindowSet(
        X=X,
        Y=Y,
        origin_pos=origin_pos,
        origin_date=origin_dates,
        target_dates=target_dates,
        split=split,
        lookback=L,
        horizon=H,
    )


def create_dummy_scaler():
    """Helper to generate a ScalerState fixture."""
    return ScalerState(
        min_=0.0,
        scale_=0.01,  # x_scaled = x * 0.01, so x_usd = x_scaled / 0.01 = x_scaled * 100
        data_min_=10.0,
        data_max_=110.0,
        n_train=800,
        fit_range=("2021-01-01", "2024-01-01"),
    )


def test_predict_window_set_shapes():
    """Verify predict_window_set outputs correct shape for PyTorch and Baseline models."""
    ws = create_dummy_window_set(N=15, L=60, H=5)

    # PyTorch LSTM
    lstm = LSTMForecaster(input_dim=1, hidden_dim=16, num_layers=1, horizon=5)
    preds_lstm = predict_window_set(lstm, ws, batch_size=8)
    assert preds_lstm.shape == (15, 5)
    assert preds_lstm.dtype == np.float32

    # Baseline LR
    lr = LinearRegressionBaseline(lookback=60, horizon=5)
    lr.fit(ws.X, ws.Y)
    preds_lr = predict_window_set(lr, ws)
    assert preds_lr.shape == (15, 5)
    assert preds_lr.dtype == np.float32


def test_build_prediction_table():
    """Verify long-format DataFrame contains all required columns and valid values."""
    ws = create_dummy_window_set(N=10, L=60, H=5)
    scaler = create_dummy_scaler()
    y_pred_scaled = np.random.uniform(0.2, 0.8, size=(10, 5)).astype(np.float32)

    df = build_prediction_table(ws, y_pred_scaled, scaler, model_name="TestModel")

    assert len(df) == 10 * 5
    expected_cols = [
        "origin_date", "target_date", "step", "y_true_usd", "y_pred_usd",
        "error_usd", "abs_error_usd", "model_name", "split"
    ]
    for c in expected_cols:
        assert c in df.columns

    assert df["model_name"].iloc[0] == "TestModel"
    assert df["split"].iloc[0] == "val"
    assert (df["abs_error_usd"] >= 0).all()


def test_assert_common_cohort():
    """Verify common cohort check catches mismatched dates or lengths."""
    ws = create_dummy_window_set(N=10, L=60, H=5)
    scaler = create_dummy_scaler()

    p1 = np.random.randn(10, 5)
    p2 = np.random.randn(10, 5)

    df1 = build_prediction_table(ws, p1, scaler, model_name="ModelA")
    df2 = build_prediction_table(ws, p2, scaler, model_name="ModelB")

    # Identical cohort should pass
    assert_common_cohort([df1, df2])

    # Cohort count mismatch should raise ShapeError
    with pytest.raises(ShapeError):
        assert_common_cohort([df1, df2.iloc[:20]])


def test_evaluate_model_pipeline():
    """Verify full evaluate_model returns ForecastResult with USD scale metrics."""
    ws = create_dummy_window_set(N=12, L=60, H=5)
    scaler = create_dummy_scaler()
    lr = LinearRegressionBaseline(lookback=60, horizon=5)
    lr.fit(ws.X, ws.Y)

    result = evaluate_model(lr, ws, scaler, model_name="LR_Test")

    assert isinstance(result, ForecastResult)
    assert result.model_name == "LR_Test"
    assert result.split == "val"
    assert len(result.predictions_df) == 12 * 5
    assert "overall" in result.metrics
    assert result.metrics["overall"].rmse > 0.0
    assert result.y_pred_usd.shape == (12, 5)
    assert result.y_true_usd.shape == (12, 5)
