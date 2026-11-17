"""1D-CNN forecasting architecture.

Adheres strictly to DESIGN.md Section 5.3 and walkthrough.md §2.3:
Input (Batch, Lookback, 1) -> Permute to (Batch, 1, Lookback)
-> Conv1d(1, C, kernel_size=3, padding=1) -> BatchNorm1d(C) -> ReLU() -> MaxPool1d(kernel_size=2)
-> Conv1d(C, C//2, kernel_size=3, padding=1) -> BatchNorm1d(C//2) -> ReLU()
-> AdaptiveAvgPool1d(1) -> Flatten() -> Dropout(p=dropout) -> Linear(C//2, Horizon).
"""

from typing import Tuple, Union
import torch
import torch.nn as nn

from src.models.base import validate_input_tensor
from src.utils.errors import ShapeError


class CNN1DForecaster(nn.Module):
    """1D Convolutional Neural Network Time-Series Forecaster.
    
    Parameters
    ----------
    input_dim : int
        Number of input feature channels (default: 1 for Close price).
    channels : int
        Number of output channels for the first Conv1d layer (C).
        Second Conv1d layer will have C // 2 channels.
    kernel_size : int
        Kernel size for both Conv1d layers (default: 3 with padding=1).
    dropout : float
        Dropout probability before final Linear projection.
    horizon : int
        Forecast horizon (H=1 for single-step, H=5 for multi-step direct).
    """

    def __init__(
        self,
        input_dim: int = 1,
        channels: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.2,
        horizon: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.horizon = horizon

        out_c1 = channels
        out_c2 = max(1, channels // 2)

        # Block 1: Conv1d -> BatchNorm -> ReLU -> MaxPool1d
        self.conv1 = nn.Conv1d(
            in_channels=input_dim,
            out_channels=out_c1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.bn1 = nn.BatchNorm1d(out_c1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # Block 2: Conv1d -> BatchNorm -> ReLU
        self.conv2 = nn.Conv1d(
            in_channels=out_c1,
            out_channels=out_c2,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.bn2 = nn.BatchNorm1d(out_c2)
        self.relu2 = nn.ReLU()

        # Readout: AdaptiveAvgPool1d -> Flatten -> Dropout -> Linear
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(p=dropout)
        self.fc = nn.Linear(out_c2, horizon)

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
        validate_input_tensor(x, expected_dim=3, expected_channels=self.input_dim, min_lookback=2)

        # Permute from (Batch, Lookback, Channels) to (Batch, Channels, Lookback) for Conv1d
        x_conv = x.permute(0, 2, 1)

        # Block 1
        h = self.conv1(x_conv)
        h = self.bn1(h)
        h = self.relu1(h)
        h = self.pool1(h)

        # Block 2
        h = self.conv2(h)
        h = self.bn2(h)
        h = self.relu2(h)

        # Readout
        h = self.global_pool(h)  # shape: (Batch, out_c2, 1)
        h = torch.flatten(h, start_dim=1)  # shape: (Batch, out_c2)
        h = self.drop(h)
        preds = self.fc(h)  # shape: (Batch, horizon)

        return preds

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
