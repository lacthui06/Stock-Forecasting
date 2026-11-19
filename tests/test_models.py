"""Unit tests for StockVision models (LSTM, CNN 1D, Baselines, Factory).

Validates DESIGN.md Section 5.3 and Section 6 (Acceptance Criteria E04).
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models.base import validate_input_tensor
from src.models.baselines import ArimaBaseline, ArimaxBaseline, LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.factory import build_model
from src.models.lstm import LSTMForecaster
from src.utils.config import AppConfig
from src.utils.errors import ConfigError, ModelNotFittedError, ShapeError


class TestModelArchitectures:
    """Test PyTorch neural architectures (LSTM and CNN 1D)."""

    def test_lstm_forward_shape_multistep(self):
        batch_size = 16
        lookback = 60
        horizon = 5
        model = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.2, horizon=horizon)
        x = torch.randn(batch_size, lookback, 1)
        out = model(x)
        assert out.shape == (batch_size, horizon)
        assert out.dtype == torch.float32

    def test_lstm_forward_shape_singlestep(self):
        batch_size = 8
        lookback = 60
        horizon = 1
        model = LSTMForecaster(input_dim=1, hidden_dim=16, num_layers=1, dropout=0.0, horizon=horizon)
        x = torch.randn(batch_size, lookback, 1)
        out = model(x)
        assert out.shape == (batch_size, 1)

    def test_lstm_invalid_shapes(self):
        model = LSTMForecaster(input_dim=1, hidden_dim=16, horizon=5)
        # 2D instead of 3D
        with pytest.raises(ShapeError):
            model(torch.randn(8, 60))

        # Channel mismatch (2 channels instead of 1)
        with pytest.raises(ShapeError):
            model(torch.randn(8, 60, 2))

    def test_lstm_gradient_backprop(self):
        model = LSTMForecaster(input_dim=1, hidden_dim=16, num_layers=2, horizon=5)
        x = torch.randn(4, 60, 1)
        out = model(x)
        loss = out.sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"

    def test_cnn_forward_shape_multistep(self):
        batch_size = 16
        lookback = 60
        horizon = 5
        model = CNN1DForecaster(input_dim=1, channels=64, kernel_size=3, dropout=0.2, horizon=horizon)
        x = torch.randn(batch_size, lookback, 1)
        out = model(x)
        assert out.shape == (batch_size, horizon)

    def test_cnn_forward_shape_singlestep(self):
        batch_size = 8
        lookback = 30
        horizon = 1
        model = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=horizon)
        x = torch.randn(batch_size, lookback, 1)
        out = model(x)
        assert out.shape == (batch_size, 1)

    def test_cnn_invalid_shapes(self):
        model = CNN1DForecaster(input_dim=1, channels=32, horizon=5)
        with pytest.raises(ShapeError):
            model(torch.randn(8, 60))

        with pytest.raises(ShapeError):
            model(torch.randn(8, 60, 3))

    def test_cnn_gradient_backprop(self):
        model = CNN1DForecaster(input_dim=1, channels=32, horizon=5)
        x = torch.randn(4, 60, 1)
        out = model(x)
        loss = out.sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"


class TestBaselines:
    """Test Statistical Baseline Models."""

    def test_linear_regression_fit_predict(self):
        np.random.seed(42)
        X = np.random.randn(100, 60, 1)
        Y = np.random.randn(100, 5)

        lr = LinearRegressionBaseline(lookback=60, horizon=5)
        assert not lr.is_fitted
        with pytest.raises(ModelNotFittedError):
            lr.predict(X[:10])

        lr.fit(X, Y)
        assert lr.is_fitted

        preds = lr.predict(X[:10])
        assert preds.shape == (10, 5)
        assert preds.dtype == np.float32

    def test_linear_regression_shape_mismatch(self):
        lr = LinearRegressionBaseline(lookback=60, horizon=5)
        X_wrong = np.random.randn(50, 40)
        Y_wrong = np.random.randn(50, 5)

        with pytest.raises(ShapeError):
            lr.fit(X_wrong, Y_wrong)

    def test_arima_fit_predict(self):
        np.random.seed(42)
        train_series = np.cumsum(np.random.randn(150)) + 100.0

        arima = ArimaBaseline(order=(5, 1, 0), horizon=5)
        assert not arima.is_fitted
        with pytest.raises(ModelNotFittedError):
            arima.predict(np.random.randn(60))

        arima.fit(train_series)
        assert arima.is_fitted

        test_win = np.cumsum(np.random.randn(60)) + 120.0
        preds = arima.predict(test_win)
        assert preds.shape == (1, 5)

        batch_wins = np.random.randn(3, 60)
        preds_batch = arima.predict(batch_wins)
        assert preds_batch.shape == (3, 5)
        assert preds_batch.dtype == np.float32

    def test_linear_regression_multivariate(self):
        np.random.seed(42)
        X = np.random.randn(100, 20, 6) # Lookback 20, 6 features
        Y = np.random.randn(100, 1)     # Horizon 1

        lr = LinearRegressionBaseline(lookback=20, horizon=1, num_features=6)
        lr.fit(X, Y)
        assert lr.is_fitted

        preds = lr.predict(X[:5])
        assert preds.shape == (5, 1)

    def test_arimax_fit_predict(self):
        np.random.seed(42)
        train_y = np.cumsum(np.random.randn(120)) + 100.0
        train_exog = np.random.randn(120, 4)

        arimax = ArimaxBaseline(order=(2, 1, 0), horizon=1)
        assert not arimax.is_fitted
        with pytest.raises(ModelNotFittedError):
            arimax.predict_range(train_y, train_exog, 10, 20)

        arimax.fit(train_y, train_exog)
        assert arimax.is_fitted
        assert arimax.count_parameters() > 0

        preds = arimax.predict_range(train_y, train_exog, start_idx=100, end_idx=119)
        assert len(preds) == 20
        assert preds.dtype == np.float32


class TestFactory:
    """Test model factory."""

    def test_build_models_from_config(self):
        cfg = AppConfig()

        lstm = build_model("lstm", cfg)
        assert isinstance(lstm, LSTMForecaster)
        assert lstm.horizon == cfg.data.horizon

        cnn = build_model("cnn", cfg)
        assert isinstance(cnn, CNN1DForecaster)
        assert cnn.horizon == cfg.data.horizon

        lr = build_model("lr", cfg)
        assert isinstance(lr, LinearRegressionBaseline)

        arima = build_model("arima", cfg)
        assert isinstance(arima, ArimaBaseline)

        bilstm = build_model("bilstm", cfg)
        assert isinstance(bilstm, LSTMForecaster)
        assert bilstm.bidirectional is True
        assert bilstm.fc.in_features == cfg.models.lstm.hidden_dim * 2

    def test_bilstm_forward_and_params(self):
        batch_size = 8
        lookback = 60
        horizon = 5
        hidden_dim = 32
        model = LSTMForecaster(
            input_dim=1,
            hidden_dim=hidden_dim,
            num_layers=2,
            dropout=0.2,
            horizon=horizon,
            bidirectional=True,
        )
        x = torch.randn(batch_size, lookback, 1)
        out = model(x)
        assert out.shape == (batch_size, horizon)
        assert model.count_parameters() > 0

        # Gradient backprop
        loss = out.sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()

    def test_build_unknown_model_raises(self):
        cfg = AppConfig()
        with pytest.raises(ConfigError):
            build_model("transformer_unknown", cfg)
