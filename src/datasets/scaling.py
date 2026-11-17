"""Train-only Min-Max scaling for StockVision.

Strictly enforces anti-leakage invariants (F02, E03, DD-04):
- The scaler is fitted EXCLUSIVELY on the training partition.
- Validates against SplitManifest to ensure train_index does not cross into val or test.
- No artificial clipping is performed (val/test values can exceed [0, 1] on all-time highs).
- Supports JSON serialization / deserialization for reproducible deployment.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.datasets.schema import SplitManifest
from src.utils.errors import DataQualityError, LeakageError, ModelNotFittedError
from src.utils.io import read_json, relpath_str, write_json
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ScalerState:
    """Immutable state and parameters of a fitted MinMaxScaler."""
    min_: float
    scale_: float
    data_min_: float
    data_max_: float
    n_train: int
    fit_range: Tuple[str, str]
    scaler_type: str = "MinMaxScaler"

    def transform(self, x: Union[np.ndarray, float]) -> np.ndarray:
        """Apply scaling: x_scaled = x * scale_ + min_.

        Preserves exact input shape (e.g. (B, L, 1), (B, H), (B,), or (N,)).
        """
        arr = np.asarray(x, dtype=np.float32)
        return (arr * self.scale_ + self.min_).astype(np.float32)

    def inverse_transform(self, x: Union[np.ndarray, float]) -> np.ndarray:
        """Invert scaling back to original USD: x_orig = (x - min_) / scale_.

        Preserves exact input shape.
        """
        arr = np.asarray(x, dtype=np.float32)
        return ((arr - self.min_) / self.scale_).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_": float(self.min_),
            "scale_": float(self.scale_),
            "data_min_": float(self.data_min_),
            "data_max_": float(self.data_max_),
            "n_train": int(self.n_train),
            "fit_range": list(self.fit_range),
            "scaler_type": self.scaler_type,
        }

    def to_json(self, path: Union[str, Path]) -> None:
        """Save scaler parameters atomically to JSON."""
        write_json(path, self.to_dict())
        logger.info("Saved ScalerState to %s", relpath_str(path))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScalerState":
        return cls(
            min_=float(data["min_"]),
            scale_=float(data["scale_"]),
            data_min_=float(data["data_min_"]),
            data_max_=float(data["data_max_"]),
            n_train=int(data["n_train"]),
            fit_range=tuple(data["fit_range"]),  # type: ignore
            scaler_type=data.get("scaler_type", "MinMaxScaler")
        )

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ScalerState":
        """Load ScalerState from JSON file."""
        data = read_json(path)
        return cls.from_dict(data)


def fit_scaler(
    train_close: Union[np.ndarray, pd.Series],
    train_index: pd.DatetimeIndex,
    manifest: SplitManifest
) -> ScalerState:
    """Fit a MinMaxScaler strictly on the training partition of Close price.

    Args:
        train_close: Close price array or Series from the train set.
        train_index: DatetimeIndex corresponding to train_close.
        manifest: Locked SplitManifest to verify anti-leakage boundary.

    Returns:
        Fitted ScalerState.

    Raises:
        LeakageError: If train_index dates exceed manifest.train_dates.
        DataQualityError: If data_max == data_min (constant price).
    """
    if len(train_close) == 0:
        raise DataQualityError("Cannot fit scaler on empty training array.")

    # Convert to 1D numpy array
    arr = np.asarray(train_close, dtype=np.float64).ravel()

    # Leakage check: Verify index falls within manifest train dates
    manifest_train_start = pd.to_datetime(manifest.train_dates[0]).date()
    manifest_train_end = pd.to_datetime(manifest.train_dates[1]).date()

    idx_start = pd.to_datetime(train_index.min()).date()
    idx_end = pd.to_datetime(train_index.max()).date()

    if idx_end > manifest_train_end:
        raise LeakageError(
            f"Data leakage detected! Training index max date ({idx_end}) "
            f"exceeds manifest train end date ({manifest_train_end})."
        )

    if idx_start < manifest_train_start:
        raise LeakageError(
            f"Training index start date ({idx_start}) "
            f"is earlier than manifest train start date ({manifest_train_start})."
        )

    # Scikit-learn fit
    sk_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    sk_scaler.fit(arr.reshape(-1, 1))

    data_min = float(sk_scaler.data_min_[0])
    data_max = float(sk_scaler.data_max_[0])

    if np.isclose(data_max, data_min):
        raise DataQualityError(
            f"Constant price series detected: min={data_min}, max={data_max}. "
            "Cannot normalize zero-range data."
        )

    state = ScalerState(
        min_=float(sk_scaler.min_[0]),
        scale_=float(sk_scaler.scale_[0]),
        data_min_=data_min,
        data_max_=data_max,
        n_train=len(arr),
        fit_range=(str(idx_start), str(idx_end)),
        scaler_type="MinMaxScaler"
    )

    logger.info(
        "Fitted ScalerState on train: min=%.2f, max=%.2f, N=%d, range=[%s, %s]",
        state.data_min_, state.data_max_, state.n_train, state.fit_range[0], state.fit_range[1]
    )
    return state
