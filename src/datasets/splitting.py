"""Fixed temporal dataset splitting and anti-leakage invariants.

Implements Fixed Splitting, SplitManifest, and assert_no_leak defined in DESIGN.md §5.7 & DEFINE.md §4.3.
"""

import json
import math
from datetime import date
from typing import List, Tuple, Union
import numpy as np
import pandas as pd

from src.datasets.schema import SplitManifest
from src.utils.errors import ConfigError, InsufficientSamplesError, LeakageError
from src.utils.io import sha256_text


def select_fold(df: pd.DataFrame, start: date, cutoff: date) -> pd.DataFrame:
    """Select sessions from start through cutoff, including the cutoff session."""
    session_dates = df.index.date
    if not (session_dates == cutoff).any():
        raise InsufficientSamplesError(f"Snapshot does not contain cutoff session {cutoff}.")
    return df.loc[(session_dates >= start) & (session_dates <= cutoff)].copy()


def lock_split(
    index: pd.DatetimeIndex,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    min_samples_per_split: int = 65  # Default lookback(60) + horizon(5)
) -> SplitManifest:
    """Create and lock immutable time-based split boundaries strictly prior to EDA.

    Args:
        index: Monotonically increasing DatetimeIndex of the dataset.
        ratios: Tuple of (train_ratio, val_ratio, test_ratio). Must sum to 1.0.
        min_samples_per_split: Minimum number of observations required per split.

    Returns:
        SplitManifest containing immutable date boundaries and row index intervals.
    """
    total_n = len(index)
    if total_n == 0:
        raise InsufficientSamplesError("Cannot split an empty dataset (0 samples).")

    r_train, r_val, r_test = ratios
    if round(r_train + r_val + r_test, 6) != 1.0:
        raise ConfigError(f"Split ratios must sum to 1.0, got {round(r_train + r_val + r_test, 6)}")

    # Floor rounding formula defined in DEFINE.md §4.3 & DESIGN.md §5.7
    n_train = math.floor(r_train * total_n)
    n_val = math.floor(r_val * total_n)
    n_test = total_n - n_train - n_val

    # Verify minimum sample counts
    if n_train < min_samples_per_split or n_val < min_samples_per_split or n_test < min_samples_per_split:
        raise InsufficientSamplesError(
            f"Insufficient samples to form valid sequences (min={min_samples_per_split}): "
            f"train={n_train}, val={n_val}, test={n_test}, total={total_n}"
        )

    # Chronological index intervals [start, end)
    train_idx = (0, n_train)
    val_idx = (n_train, n_train + n_val)
    test_idx = (n_train + n_val, total_n)

    # Date boundaries
    train_dates = (str(index[train_idx[0]].date()), str(index[train_idx[1] - 1].date()))
    val_dates = (str(index[val_idx[0]].date()), str(index[val_idx[1] - 1].date()))
    test_dates = (str(index[test_idx[0]].date()), str(index[test_idx[1] - 1].date()))

    # Chronological invariant check: train_end < val_start and val_end < test_start
    if index[train_idx[1] - 1] >= index[val_idx[0]] or index[val_idx[1] - 1] >= index[test_idx[0]]:
        raise LeakageError("Splitting violates chronological order: overlapping boundary dates detected.")

    raw_manifest_data = {
        "train_indices": list(train_idx),
        "val_indices": list(val_idx),
        "test_indices": list(test_idx),
        "train_dates": list(train_dates),
        "val_dates": list(val_dates),
        "test_dates": list(test_dates),
        "train_count": n_train,
        "val_count": n_val,
        "test_count": n_test,
        "total_count": total_n,
        "ratios": list(ratios)
    }

    manifest_hash = sha256_text(json.dumps(raw_manifest_data, sort_keys=True))

    return SplitManifest(
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        train_dates=train_dates,
        val_dates=val_dates,
        test_dates=test_dates,
        train_count=n_train,
        val_count=n_val,
        test_count=n_test,
        total_count=total_n,
        ratios=ratios,
        manifest_hash=manifest_hash
    )


def recount_split(
    index: pd.DatetimeIndex,
    fixed_manifest: SplitManifest
) -> SplitManifest:
    """Recalculate index counts after cleaning while strictly preserving original calendar date boundaries.

    Prevents date boundary drift (DD-04 Confirmed).
    """
    total_n = len(index)
    train_start_d = pd.to_datetime(fixed_manifest.train_dates[0])
    train_end_d = pd.to_datetime(fixed_manifest.train_dates[1])
    val_start_d = pd.to_datetime(fixed_manifest.val_dates[0])
    val_end_d = pd.to_datetime(fixed_manifest.val_dates[1])
    test_start_d = pd.to_datetime(fixed_manifest.test_dates[0])
    test_end_d = pd.to_datetime(fixed_manifest.test_dates[1])

    train_mask = (index >= train_start_d) & (index <= train_end_d)
    val_mask = (index >= val_start_d) & (index <= val_end_d)
    test_mask = (index >= test_start_d) & (index <= test_end_d)

    n_train = int(train_mask.sum())
    n_val = int(val_mask.sum())
    n_test = int(test_mask.sum())

    train_idx = (0, n_train)
    val_idx = (n_train, n_train + n_val)
    test_idx = (n_train + n_val, n_train + n_val + n_test)

    raw_manifest_data = {
        "train_indices": list(train_idx),
        "val_indices": list(val_idx),
        "test_indices": list(test_idx),
        "train_dates": list(fixed_manifest.train_dates),
        "val_dates": list(fixed_manifest.val_dates),
        "test_dates": list(fixed_manifest.test_dates),
        "train_count": n_train,
        "val_count": n_val,
        "test_count": n_test,
        "total_count": total_n,
        "ratios": list(fixed_manifest.ratios)
    }

    manifest_hash = sha256_text(json.dumps(raw_manifest_data, sort_keys=True))

    return SplitManifest(
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        train_dates=fixed_manifest.train_dates,
        val_dates=fixed_manifest.val_dates,
        test_dates=fixed_manifest.test_dates,
        train_count=n_train,
        val_count=n_val,
        test_count=n_test,
        total_count=total_n,
        ratios=fixed_manifest.ratios,
        manifest_hash=manifest_hash
    )


def assert_no_leak(
    manifest: SplitManifest,
    target_indices: Union[List[int], np.ndarray],
    split_name: str
) -> None:
    """Verify that every target in the given set resides strictly within the split boundaries.

    Raises:
        LeakageError: If any target index crosses outside the split interval.
    """
    if split_name == "train":
        start_idx, end_idx = manifest.train_indices
    elif split_name in ("val", "validation"):
        start_idx, end_idx = manifest.val_indices
    elif split_name == "test":
        start_idx, end_idx = manifest.test_indices
    else:
        raise ValueError(f"Unknown split name: {split_name}")

    t_arr = np.array(target_indices)
    if len(t_arr) == 0:
        return

    min_t = int(t_arr.min())
    max_t = int(t_arr.max())

    if min_t < start_idx or max_t >= end_idx:
        raise LeakageError(
            f"Data leakage detected in {split_name} split! "
            f"Targets range [{min_t}, {max_t}], but {split_name} interval is [{start_idx}, {end_idx - 1}]."
        )
