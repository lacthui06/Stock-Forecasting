"""Base interfaces, protocols, and validation utilities for StockVision forecasting models.

Complies strictly with DESIGN.md Section 5.3 and DEFINE.md tensor contracts.
"""

from typing import Any, Dict, Protocol, Tuple, Union, runtime_checkable
import numpy as np
import torch
import torch.nn as nn

from src.utils.errors import ShapeError


@runtime_checkable
class ForecastModel(Protocol):
    """Protocol defining the interface for all PyTorch forecasting models."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass taking input tensor (Batch, Lookback, InputDim) -> (Batch, Horizon)."""
        ...

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        ...


def validate_input_tensor(
    x: torch.Tensor,
    expected_dim: int = 3,
    expected_channels: int = 1,
    min_lookback: int = 1,
) -> None:
    """Validate input tensor shape against contract.
    
    Expected shape for deep learning models is (Batch, Lookback, Channels).
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}")

    if x.ndim != expected_dim:
        raise ShapeError(
            expected=f"{expected_dim}D tensor (Batch, Lookback, Channels)",
            actual=f"{x.ndim}D tensor with shape {tuple(x.shape)}",
            message=f"Input tensor must be {expected_dim}-dimensional (Batch, Lookback, Channels), got shape {tuple(x.shape)}",
        )

    if x.shape[1] < min_lookback:
        raise ShapeError(
            expected=f"Lookback >= {min_lookback}",
            actual=f"Lookback = {x.shape[1]}",
            message=f"Sequence length ({x.shape[1]}) is shorter than required minimum ({min_lookback})",
        )

    if x.shape[2] != expected_channels:
        raise ShapeError(
            expected=f"Channels = {expected_channels}",
            actual=f"Channels = {x.shape[2]}",
            message=f"Expected {expected_channels} feature channel(s), got {x.shape[2]}",
        )
