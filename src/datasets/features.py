"""Causal feature extraction for StockVision.

Strictly causal: features at time t depend ONLY on data available at or before time t.
No future leakage, no centering across the entire time axis.
"""

from typing import List, Optional
import numpy as np
import pandas as pd

from src.utils.errors import DataQualityError, SchemaMismatchError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_features(
    df: pd.DataFrame,
    target_col: str = "Close",
    additional_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """Extract causal features from clean price DataFrame.

    In the core univariate formulation (F02, F03, F08), this extracts the `target_col`
    (Close price) formatted as float32.

    Args:
        df: Input price DataFrame with DatetimeIndex.
        target_col: Name of the primary price column (default: "Close").
        additional_cols: Optional list of additional causal feature columns.

    Returns:
        DataFrame containing extracted causal feature(s) with preserved DatetimeIndex.
    """
    if target_col not in df.columns:
        raise SchemaMismatchError(
            f"Target column '{target_col}' not found in dataframe columns: {list(df.columns)}"
        )

    cols = [target_col]
    if additional_cols:
        for c in additional_cols:
            if c not in df.columns:
                raise SchemaMismatchError(f"Requested feature column '{c}' not found in DataFrame.")
            if c not in cols:
                cols.append(c)

    feat_df = df[cols].copy()

    # Ensure float32 for deep learning efficiency
    for col in cols:
        feat_df[col] = feat_df[col].astype(np.float32)

    logger.info("Extracted features with shape %s for target '%s'", feat_df.shape, target_col)
    return feat_df


REDUCED_FEATURE_COLUMNS = [
    "log_return",
    "intraday_spread",
    "volume_ratio",
    "trend_dist_ma20",
]

FULL_FEATURE_COLUMNS = [
    "log_return",
    "intraday_body",
    "intraday_spread",
    "volume_ratio",
    "rsi_14_norm",
    "trend_dist_ma20",
]


def build_quantitative_features(df: pd.DataFrame, reduced: bool = True) -> pd.DataFrame:
    """Extract strictly causal stationary quantitative features from OHLCV data.

    Default (`reduced=True`) returns the 4 minimal orthogonal I(0) dimensions selected after
    multicollinearity pruning (dropping `intraday_body` r=0.83 with `log_return` and
    `rsi_14_norm` r=0.86 with `trend_dist_ma20`):
    1. log_return: ln(Close_t / Close_{t-1})
    2. intraday_spread: (High_t - Low_t) / Close_t
    3. volume_ratio: ln(Volume_t / MA20(Volume))
    4. trend_dist_ma20: (Close_t - MA20(Close)) / MA20(Close)

    When `reduced=False`, returns all 6 full causal dimensions including `intraday_body`
    and `rsi_14_norm`.

    Args:
        df: Input DataFrame containing 'Open', 'High', 'Low', 'Close', 'Volume' with DatetimeIndex.
        reduced: If True (default), return the 4 minimal orthogonal features; otherwise 6 features.

    Returns:
        DataFrame with 4 (or 6) float32 feature columns and preserved DatetimeIndex.
    """
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise SchemaMismatchError(f"Required column '{col}' missing for quantitative feature extraction.")

    close = df["Close"].values.astype(np.float64)
    open_p = df["Open"].values.astype(np.float64)
    high = df["High"].values.astype(np.float64)
    low = df["Low"].values.astype(np.float64)
    vol = df["Volume"].values.astype(np.float64)

    # 1. Log return (causal: depends on Close_t and Close_{t-1})
    log_ret = np.zeros_like(close)
    log_ret[1:] = np.diff(np.log(np.maximum(close, 1e-6)))

    # 2. Intraday spread (High - Low) / Close
    intraday_spread = (high - low) / np.maximum(close, 1e-6)

    # 3. Volume ratio compared to rolling 20-day mean
    vol_s = pd.Series(vol, index=df.index)
    vol_ma20 = vol_s.rolling(window=20, min_periods=1).mean().values
    vol_ratio = np.log(np.maximum(vol, 1.0) / np.maximum(vol_ma20, 1.0))

    # 4. Trend distance to rolling 20-day Close MA
    close_s = pd.Series(close, index=df.index)
    close_ma20 = close_s.rolling(window=20, min_periods=1).mean().values
    trend_dist = (close - close_ma20) / np.maximum(close_ma20, 1e-6)

    feature_map = {
        "log_return": log_ret.astype(np.float32),
        "intraday_spread": intraday_spread.astype(np.float32),
        "volume_ratio": vol_ratio.astype(np.float32),
        "trend_dist_ma20": trend_dist.astype(np.float32),
    }

    if not reduced:
        # 5. Intraday body (Close - Open) / Open
        intraday_body = (close - open_p) / np.maximum(open_p, 1e-6)

        # 6. RSI (14) normalized to [-1, 1]
        delta = pd.Series(close, index=df.index).diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.rolling(window=14, min_periods=1).mean()
        avg_loss = loss.rolling(window=14, min_periods=1).mean()
        rs = avg_gain / np.maximum(avg_loss, 1e-6)
        rsi = (100.0 - (100.0 / (1.0 + rs))).values
        rsi_norm = (rsi - 50.0) / 50.0

        feature_map = {
            "log_return": log_ret.astype(np.float32),
            "intraday_body": intraday_body.astype(np.float32),
            "intraday_spread": intraday_spread.astype(np.float32),
            "volume_ratio": vol_ratio.astype(np.float32),
            "rsi_14_norm": rsi_norm.astype(np.float32),
            "trend_dist_ma20": trend_dist.astype(np.float32),
        }

    feat_df = pd.DataFrame(feature_map, index=df.index)
    logger.info("Built %d-dimensional quantitative features with shape %s", feat_df.shape[1], feat_df.shape)
    return feat_df
