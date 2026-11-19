"""Sliding window sequence generation and PyTorch Dataset/DataLoader for StockVision.

Strictly enforces anti-leakage invariants (F02, E03, E05):
- Validates sequence boundaries: all targets for a split [a, b) strictly lie within [a, b).
- Lookback window of length L (default: 60) draws from valid historical observations.
- Train DataLoader shuffles windows within the train set (shuffle=True).
- Val and Test DataLoaders maintain deterministic chronological sequence (shuffle=False).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.datasets.schema import SplitManifest
from src.utils.errors import InsufficientSamplesError, ShapeError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class WindowSet:
    """Container holding sliced features, targets, and chronological index alignments."""
    X: np.ndarray             # Shape: (B, lookback, 1), float32
    Y: np.ndarray             # Shape: (B, horizon), float32
    origin_pos: np.ndarray    # Shape: (B,), int64 (index of t in global series)
    origin_date: pd.DatetimeIndex  # Shape: (B,) (timestamp of t)
    target_dates: np.ndarray  # Shape: (B, horizon), object/string (timestamps of t+1..t+H)
    split: str                # 'train', 'val', or 'test'
    lookback: int
    horizon: int

    @property
    def batch_count(self) -> int:
        return len(self.X)

    def __len__(self) -> int:
        return len(self.X)


class WindowDataset(Dataset):
    """PyTorch Dataset wrapping a WindowSet for deep learning training and evaluation."""

    def __init__(self, window_set: WindowSet):
        self.window_set = window_set
        self.X_tensor = torch.from_numpy(window_set.X).float()
        self.Y_tensor = torch.from_numpy(window_set.Y).float()

    def __len__(self) -> int:
        return len(self.window_set)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X_tensor[idx], self.Y_tensor[idx]

    @property
    def origin_pos(self) -> np.ndarray:
        return self.window_set.origin_pos

    @property
    def origin_date(self) -> pd.DatetimeIndex:
        return self.window_set.origin_date

    @property
    def target_dates(self) -> np.ndarray:
        return self.window_set.target_dates


def make_windows(
    series: Union[np.ndarray, pd.Series, pd.DataFrame],
    index: pd.DatetimeIndex,
    manifest: SplitManifest,
    split: Literal["train", "val", "test"],
    lookback: int = 60,
    horizon: int = 5,
    target_series: Optional[Union[np.ndarray, pd.Series]] = None,
) -> WindowSet:
    """Generate strictly causal sliding windows for a specified partition.

    Supports both univariate (1 feature) and multivariate (F >= 1 features).

    Boundary logic:
    For a split interval [a, b):
    - Origin t is valid if:
        1. It has full lookback history: t - lookback + 1 >= 0  (i.e., t >= lookback - 1)
        2. Targets start at or after a: t + 1 >= a  (i.e., t >= a - 1)
        3. Entire horizon lies within [a, b): t + horizon <= b - 1
    - For train (a=0): t ranges from lookback - 1 to b - 1 - horizon.
    - For val/test (a > 0): t ranges from max(lookback - 1, a - 1) to b - 1 - horizon.

    Args:
        series: 1D array or 2D array/DataFrame of features (shape (N,) or (N, F)).
        index: DatetimeIndex corresponding to the full series.
        manifest: Locked SplitManifest.
        split: 'train', 'val', or 'test'.
        lookback: Input window size L (default: 60).
        horizon: Prediction horizon H (default: 5).
        target_series: Optional 1D target array for Y. If None, uses series[:, 0].

    Returns:
        WindowSet with X shape (B, lookback, F) and Y shape (B, horizon).

    Raises:
        ShapeError: If series or index shapes are mismatched or invalid.
        InsufficientSamplesError: If samples in split cannot support lookback + horizon.
    """
    raw_arr = np.asarray(series)
    if raw_arr.ndim == 1:
        features = raw_arr[:, np.newaxis]
    elif raw_arr.ndim == 2:
        features = raw_arr
    else:
        raise ShapeError(
            expected="1D or 2D array (N, F)",
            actual=f"{raw_arr.shape}",
            message=f"Series must be 1D or 2D, got ndim={raw_arr.ndim}"
        )

    if target_series is not None:
        target_arr = np.asarray(target_series)
        if target_arr.ndim == 2 and target_arr.shape[1] == 1:
            target_arr = target_arr.ravel()
        elif target_arr.ndim != 1:
            raise ShapeError(
                expected="1D target series",
                actual=f"{target_arr.shape}",
                message=f"Target series must be 1D, got ndim={target_arr.ndim}"
            )
    else:
        target_arr = features[:, 0]

    if len(features) != len(index):
        raise ShapeError(
            expected=f"len(index)=={len(index)}",
            actual=f"len(series)=={len(features)}",
            message="Series and DatetimeIndex lengths must match exactly."
        )

    if len(target_arr) != len(index):
        raise ShapeError(
            expected=f"len(index)=={len(index)}",
            actual=f"len(target_series)=={len(target_arr)}",
            message="Target series and DatetimeIndex lengths must match exactly."
        )

    if lookback <= 0 or horizon <= 0:
        raise ShapeError(
            expected="lookback > 0 and horizon > 0",
            actual=f"lookback={lookback}, horizon={horizon}"
        )

    # Determine split boundary interval [a, b)
    if split == "train":
        a, b = manifest.train_indices
    elif split == "val":
        a, b = manifest.val_indices
    elif split == "test":
        a, b = manifest.test_indices
    else:
        raise ValueError(f"Unknown split '{split}', must be 'train', 'val', or 'test'.")

    # Minimum start origin ensuring lookback is satisfied and target starts >= a
    t_min = max(lookback - 1, a - 1)
    # Maximum origin ensuring target ends <= b - 1
    t_max = b - 1 - horizon

    if t_min > t_max:
        required_samples = (lookback + horizon) if split == "train" else (horizon + 1)
        actual_samples = b - a
        raise InsufficientSamplesError(
            f"Insufficient samples in split '{split}': interval [{a}, {b}) has {actual_samples} samples, "
            f"but requires at least {required_samples} samples for lookback={lookback}, horizon={horizon}."
        )

    origins = np.arange(t_min, t_max + 1, dtype=np.int64)
    B = len(origins)
    num_features = features.shape[1]

    X = np.empty((B, lookback, num_features), dtype=np.float32)
    Y = np.empty((B, horizon), dtype=np.float32)
    target_dates_list = []

    for i, t in enumerate(origins):
        # Historical context: t - lookback + 1 up to t inclusive (length = lookback)
        X[i, :, :] = features[t - lookback + 1 : t + 1, :]
        # Future targets: t + 1 up to t + horizon inclusive (length = horizon)
        Y[i, :] = target_arr[t + 1 : t + 1 + horizon]
        # Target timestamps
        target_dates_list.append(index[t + 1 : t + 1 + horizon])

    origin_dates = index[origins]
    target_dates = np.array(target_dates_list)

    logger.info(
        "Built %d windows for split '%s' (X: %s, Y: %s, origins: %s -> %s)",
        B, split, X.shape, Y.shape, str(origin_dates[0].date()), str(origin_dates[-1].date())
    )

    return WindowSet(
        X=X,
        Y=Y,
        origin_pos=origins,
        origin_date=origin_dates,
        target_dates=target_dates,
        split=split,
        lookback=lookback,
        horizon=horizon
    )


def create_dataloaders(
    train_ds: WindowDataset,
    val_ds: WindowDataset,
    test_ds: WindowDataset,
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders with strict adherence to time-series training rules.

    - Train: shuffle=True (windows are independent training pairs after split).
    - Val & Test: shuffle=False (preserves chronological evaluation sequence).
    """
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )

    logger.info(
        "Created DataLoaders: Train=%d batches, Val=%d batches, Test=%d batches (batch_size=%d)",
        len(train_loader), len(val_loader), len(test_loader), batch_size
    )
    return train_loader, val_loader, test_loader
