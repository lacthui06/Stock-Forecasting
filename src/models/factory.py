"""Factory module for creating model instances based on AppConfig.

Adheres strictly to DESIGN.md Section 5.3.
"""

from typing import Any, Optional, Union
import torch.nn as nn

from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.utils.config import AppConfig
from src.utils.errors import ConfigError


def build_model(
    model_name: str,
    cfg: AppConfig,
    horizon: Optional[int] = None,
) -> Union[nn.Module, LinearRegressionBaseline, ArimaBaseline]:
    """Build a forecasting model instance from configuration.
    
    Parameters
    ----------
    model_name : str
        Model identifier: 'lstm', 'cnn', 'lr', 'linear_regression', or 'arima'.
    cfg : AppConfig
        Application configuration containing model and data hyperparameters.
    horizon : Optional[int]
        Forecast horizon override (defaults to cfg.data.horizon if None).
        
    Returns
    -------
    Union[nn.Module, LinearRegressionBaseline, ArimaBaseline]
        Instantiated model ready for training or evaluation.
    """
    h = horizon if horizon is not None else cfg.data.horizon
    name = model_name.strip().lower()

    if name == "lstm":
        return LSTMForecaster(
            input_dim=1,
            hidden_dim=cfg.models.lstm.hidden_dim,
            num_layers=cfg.models.lstm.num_layers,
            dropout=cfg.models.lstm.dropout,
            horizon=h,
            bidirectional=False,
        )

    if name in ("bilstm", "bi_lstm"):
        return LSTMForecaster(
            input_dim=1,
            hidden_dim=cfg.models.lstm.hidden_dim,
            num_layers=cfg.models.lstm.num_layers,
            dropout=cfg.models.lstm.dropout,
            horizon=h,
            bidirectional=True,
        )

    if name in ("cnn", "1d_cnn", "cnn1d"):
        # cfg.models.cnn.filters has [64, 32]
        c = cfg.models.cnn.filters[0] if cfg.models.cnn.filters else 64
        return CNN1DForecaster(
            input_dim=1,
            channels=c,
            kernel_size=cfg.models.cnn.kernel_size,
            dropout=cfg.models.cnn.dropout,
            horizon=h,
        )

    if name in ("lr", "linear_regression", "linear"):
        return LinearRegressionBaseline(
            lookback=cfg.data.lookback,
            horizon=h,
        )

    if name == "arima":
        return ArimaBaseline(
            order=tuple(cfg.models.arima.order),
            horizon=h,
        )

    raise ConfigError(
        f"Unknown model name '{model_name}'. Supported models: 'lstm', 'cnn', 'lr', 'arima'"
    )
