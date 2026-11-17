"""Data collection and snapshot management from Yahoo Finance for StockVision.

Implements F01, E01, and immutable snapshot caching defined in DESIGN.md §5.7.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd
import yfinance as yf

from src.datasets.schema import Snapshot
from src.utils.config import DataConfig
from src.utils.errors import (
    ConfigError,
    DataSourceError,
    DataQualityError,
    SchemaMismatchError,
)
from src.utils.io import atomic_write, ensure_dir, sha256_file, write_json


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _clean_yfinance_df(df: pd.DataFrame) -> pd.DataFrame:
    """Format index and columns from yfinance history response."""
    if df.empty:
        return df

    # Reset multi-level columns if any (can happen with newer yfinance versions)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Convert DatetimeIndex to timezone-naive UTC
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        df.index.name = "Date"

    return df


def collect_snapshot(
    cfg: DataConfig,
    root: Union[str, Path] = "data/raw",
    *,
    allow_cache: bool = True,
    force_refresh: bool = False
) -> Tuple[pd.DataFrame, Snapshot]:
    """Collect historical OHLCV data from Yahoo Finance and save as an immutable snapshot.

    Args:
        cfg: DataConfig containing ticker, period, interval, auto_adjust, etc.
        root: Root directory where raw snapshots are stored.
        allow_cache: If True, returns existing snapshot on disk if available.
        force_refresh: If True, forces re-download even if cache exists.

    Returns:
        Tuple of (DataFrame of prices, Snapshot metadata).
    """
    root_path = Path(root)
    ensure_dir(root_path)

    # 1. Search existing snapshots in cache if allowed
    if allow_cache and not force_refresh:
        for snap_dir in root_path.iterdir():
            if snap_dir.is_dir() and snap_dir.name.startswith(f"{cfg.ticker}_{cfg.period}_"):
                csv_path = snap_dir / "prices.csv"
                meta_path = snap_dir / "metadata.json"
                if csv_path.exists() and meta_path.exists():
                    try:
                        with open(meta_path, "r", encoding="utf-8") as f:
                            meta_dict = json.load(f)
                        # Verify checksum
                        current_hash = sha256_file(csv_path)
                        if current_hash == meta_dict.get("checksum_sha256"):
                            df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
                            meta_dict["from_cache"] = True
                            return df, Snapshot.from_dict(meta_dict)
                    except Exception:
                        pass  # Invalid cache, fallback to re-fetch

    # 2. Fetch fresh data from yfinance
    try:
        yf_ticker = yf.Ticker(cfg.ticker)
        raw_df = yf_ticker.history(
            period=cfg.period,
            interval=cfg.interval,
            auto_adjust=cfg.auto_adjust
        )
    except Exception as e:
        raise DataSourceError(f"Network or yfinance API failure while fetching {cfg.ticker}: {e}") from e

    if raw_df is None or raw_df.empty:
        raise DataSourceError(f"Yahoo Finance returned empty dataset for ticker {cfg.ticker} (period={cfg.period}).")

    df = _clean_yfinance_df(raw_df)

    # 3. Validate minimal schema
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SchemaMismatchError(f"Missing required price columns from source: {missing_cols}")

    # Ensure strictly ascending date index
    df = df.sort_index()

    # Drop latest unclosed candle if last candle is still forming (same calendar day)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    if len(df) > 0:
        last_date = df.index[-1].to_pydatetime()
        if last_date.date() == now_utc.date() and now_utc.hour < 21:  # US market closes at 20:00/21:00 UTC
            df = df.iloc[:-1]

    if df.empty:
        raise DataSourceError(f"No completed trading sessions found for {cfg.ticker}.")

    actual_start = str(df.index[0].date())
    actual_end = str(df.index[-1].date())
    retrieved_at = datetime.now(timezone.utc).isoformat()
    row_count = len(df)

    # 4. Serialize to CSV and compute checksum
    csv_content = df.to_csv(float_format="%.17g")
    temp_hash = sha256_file_text = __import__("hashlib").sha256(csv_content.encode("utf-8")).hexdigest()
    snapshot_id = f"{cfg.ticker}_{cfg.period}_{temp_hash[:12]}"

    snapshot_dir = root_path / snapshot_id
    ensure_dir(snapshot_dir)
    csv_file = snapshot_dir / "prices.csv"
    meta_file = snapshot_dir / "metadata.json"

    atomic_write(csv_file, csv_content)
    real_hash = sha256_file(csv_file)

    meta = Snapshot(
        snapshot_id=snapshot_id,
        path=str(csv_file),
        ticker=cfg.ticker,
        actual_start=actual_start,
        actual_end=actual_end,
        retrieved_at_utc=retrieved_at,
        request_params={
            "period": cfg.period,
            "interval": cfg.interval,
            "auto_adjust": cfg.auto_adjust,
            "target_col": cfg.target_col
        },
        checksum_sha256=real_hash,
        from_cache=False,
        row_count=row_count
    )

    write_json(meta_file, meta.to_dict())
    return df, meta


def load_snapshot(snapshot_id: str, root: Union[str, Path] = "data/raw") -> Tuple[pd.DataFrame, Snapshot]:
    """Load an existing snapshot from disk and strictly verify its SHA256 checksum."""
    snapshot_dir = Path(root) / snapshot_id
    csv_file = snapshot_dir / "prices.csv"
    meta_file = snapshot_dir / "metadata.json"

    if not csv_file.exists() or not meta_file.exists():
        raise DataSourceError(f"Snapshot directory or files not found: {snapshot_dir}")

    with open(meta_file, "r", encoding="utf-8") as f:
        meta_dict = json.load(f)

    # Checksum validation
    current_hash = sha256_file(csv_file)
    expected_hash = meta_dict.get("checksum_sha256")
    if current_hash != expected_hash:
        raise DataQualityError(
            f"Snapshot integrity violation in {snapshot_id}: expected checksum {expected_hash}, got {current_hash}."
        )

    df = pd.read_csv(csv_file, index_col="Date", parse_dates=True)
    meta_dict["from_cache"] = True
    return df, Snapshot.from_dict(meta_dict)
