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
