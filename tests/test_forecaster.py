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
from src.predict.forecaster import (
    ForecastResult,
    evaluate_model,
    forecast_direct,
    forecast_recursive,
    predict_window_set,
)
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


@pytest.mark.parametrize("growth", [1.0, 1.02])
def test_recursive_logreturn_compounds_from_previous_predicted_close(growth):
    class FixedReturn(torch.nn.Module):
        def forward(self, inputs):
            return inputs.new_full((len(inputs), 1), np.log(growth))

    scaler = ScalerState(-0.25, 0.01, 25, 125, 800, ("2021-01-01", "2024-01-01"))
    windows = scaler.transform(np.array([[[90], [100]], [[110], [120]]]))
    predicted = forecast_recursive(
        FixedReturn(), windows, device=torch.device("cpu"), logreturn_scaler=scaler,
    )
    expected = np.array([[100], [120]]) * growth ** np.arange(1, 6)
    np.testing.assert_allclose(scaler.inverse_transform(predicted), expected, rtol=1e-6)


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


def test_forecast_direct():
    """Verify forecast_direct yields shape (N, horizon) and finite values."""
    N, L, H = 14, 60, 5
    X = np.random.uniform(0.1, 0.9, size=(N, L, 1)).astype(np.float32)
    model = LSTMForecaster(input_dim=1, hidden_dim=16, num_layers=1, horizon=H)

    preds = forecast_direct(model, X, batch_size=8)
    assert preds.shape == (N, H)
    assert np.isfinite(preds).all()
    assert preds.dtype == np.float32


def test_forecast_recursive_and_anti_leakage_spy():
    """Verify forecast_recursive rolls out step-by-step without reading future actuals (E08)."""
    N, L, steps = 10, 30, 5
    X = np.random.uniform(0.2, 0.8, size=(N, L, 1)).astype(np.float32)
    # Distinct ground truth that must never be leaked
    Y_future_actuals = np.full((N, steps), 999.0, dtype=np.float32)

    class SpySingleStepModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.horizon = 1
            self.calls = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Capture the input tensor seen by the model
            x_np = x.detach().cpu().numpy()
            self.calls.append(x_np.copy())
            # Return predictable deterministic output: last observation + 0.05
            return x[:, -1, :] + 0.05

    spy_model = SpySingleStepModel()
    preds = forecast_recursive(spy_model, X, steps=steps, batch_size=N)

    # 1. Output shape contract
    assert preds.shape == (N, steps)
    assert np.isfinite(preds).all()

    # 2. Anti-leakage verification:
    # Model was called exactly `steps` times
    assert len(spy_model.calls) == steps

    for step_idx, call_input in enumerate(spy_model.calls):
        # Must never contain any future ground truth (999.0)
        assert 999.0 not in call_input

        if step_idx > 0:
            # At step h > 0, the newest input at index -1 MUST equal the previous prediction
            expected_prev_pred = preds[:, step_idx - 1]
            actual_appended = call_input[:, -1, 0]
            np.testing.assert_allclose(actual_appended, expected_prev_pred, rtol=1e-5)


def test_evaluate_model_recursive_pipeline():
    """Verify evaluate_model works seamlessly with forecast_method='recursive'."""
    ws = create_dummy_window_set(N=8, L=30, H=5)
    scaler = create_dummy_scaler()
    single_lstm = LSTMForecaster(input_dim=1, hidden_dim=16, num_layers=1, horizon=1)

    result = evaluate_model(
        single_lstm,
        ws,
        scaler,
        model_name="LSTM_Recursive",
        forecast_method="recursive",
    )

    assert isinstance(result, ForecastResult)
    assert result.forecast_method == "recursive"
    assert result.predictions_df["forecast_method"].iloc[0] == "recursive"
    assert len(result.predictions_df) == 8 * 5
    assert result.y_pred_usd.shape == (8, 5)
