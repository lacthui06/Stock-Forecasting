"""Vanilla LSTM forecasting architecture.

Adheres strictly to DESIGN.md Section 5.3:
Input (Batch, Lookback, 1) -> LSTM(num_layers, hidden_dim, dropout) -> Last Step Readout -> Linear(hidden_dim, Horizon).
"""

from typing import Tuple, Union
import torch
import torch.nn as nn

from src.models.base import validate_input_tensor
from src.utils.errors import ShapeError


class LSTMForecaster(nn.Module):
    """Vanilla LSTM Multi-step / Single-step Time-Series Forecaster.
    
    Parameters
    ----------
    input_dim : int
        Number of input feature channels (default: 1 for Close price).
    hidden_dim : int
        Dimension of LSTM hidden state.
    num_layers : int
        Number of stacked LSTM recurrent layers.
    dropout : float
        Dropout probability between stacked LSTM layers (only applied if num_layers > 1).
    horizon : int
        Forecast horizon (H=1 for single-step, H=5 for multi-step direct).
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizon: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.horizon = horizon

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.fc = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (Batch, Lookback, input_dim).
            
        Returns
        -------
        torch.Tensor
            Forecast tensor of shape (Batch, horizon).
        """
        validate_input_tensor(x, expected_dim=3, expected_channels=self.input_dim, min_lookback=1)

        # out: (Batch, Lookback, hidden_dim), (h_n, c_n)
        out, _ = self.lstm(x)

        # Readout from the final time-step
        last_hidden = out[:, -1, :]  # shape: (Batch, hidden_dim)

        preds = self.fc(last_hidden)  # shape: (Batch, horizon)
        return preds

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
