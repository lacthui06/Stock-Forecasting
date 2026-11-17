"""Pipeline coordination and CLI entry points for StockVision.

Strictly follows clean architecture (L0 -> L5) and DD-02:
- Decouples execution stages: collection -> split -> eda -> preprocess -> training -> evaluation.
- All runs generate immutable outputs under outputs/runs/<run_id>/.
"""

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd

from src.datasets.cleaning import apply_policy, create_default_policy, save_policy
from src.datasets.collection import collect_snapshot, load_snapshot
from src.datasets.eda import run_eda as datasets_run_eda
from src.datasets.features import build_features
from src.datasets.scaling import ScalerState, fit_scaler
from src.datasets.schema import EDAReport, ReviewPolicy, Snapshot, SplitManifest
from src.datasets.splitting import assert_no_leak, lock_split
from src.datasets.validation import validate_prices
from src.datasets.windows import WindowSet, make_windows
from src.utils.config import AppConfig, load_config
from src.utils.io import relpath_str, write_json
from src.utils.logging_utils import get_logger
from src.utils.provenance import RunContext, create_run
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


def run_collection(cfg: AppConfig, root: str = "data/raw") -> Tuple[pd.DataFrame, Snapshot]:
    """Stage 1: Collect immutable market snapshot and verify SHA256 checksum."""
    logger.info("Starting data collection for ticker '%s' (period='%s')", cfg.data.ticker, cfg.data.period)
    df, snapshot = collect_snapshot(cfg.data, root=root)
    logger.info("Collected %d candles from %s to %s", len(df), snapshot.actual_start, snapshot.actual_end)
    return df, snapshot


def run_split(cfg: AppConfig, df: pd.DataFrame) -> SplitManifest:
    """Stage 2: Validate prices and lock chronological SplitManifest before EDA (DD-04)."""
    logger.info("Validating prices and locking split boundaries (70/15/15)...")
    report = validate_prices(df, cfg.data)
    if not report.is_clean:
        logger.warning("Data quality issues flagged: %d issues", len(report.issues))
    else:
        logger.info("Data quality validation clean: 0 issues")

    ratios = (cfg.data.train_ratio, cfg.data.val_ratio, cfg.data.test_ratio)
    manifest = lock_split(df.index, ratios)
    logger.info(
        "Locked SplitManifest: Train=%d (%s->%s), Val=%d (%s->%s), Test=%d (%s->%s)",
        manifest.train_count, manifest.train_dates[0], manifest.train_dates[1],
        manifest.val_count, manifest.val_dates[0], manifest.val_dates[1],
        manifest.test_count, manifest.test_dates[0], manifest.test_dates[1]
    )
    return manifest


def run_eda(
    cfg: AppConfig,
    df: pd.DataFrame,
    manifest: SplitManifest,
    ctx: RunContext
) -> EDAReport:
    """Stage 3: Run EDA strictly on Train partition and save artifacts to run folder."""
    eda_dir = ctx.eda_dir
    logger.info("Executing EDA strictly on Train partition -> %s", relpath_str(eda_dir))
    report = datasets_run_eda(df, manifest, output_dir=eda_dir, target_col=cfg.data.target_col)

    # Save default approved review policy for reproducibility (DD-04)
    policy = create_default_policy(findings_hash=manifest.manifest_hash, approved=True, action="no_op")
    save_policy(policy, eda_dir / "approved_policy.yaml")

    return report


def run_preprocess(
    cfg: AppConfig,
    df: pd.DataFrame,
    manifest: SplitManifest,
    ctx: RunContext,
    policy: Optional[ReviewPolicy] = None
) -> Tuple[WindowSet, WindowSet, WindowSet, ScalerState]:
    """Stage 4: Apply cleaning policy, fit scaler strictly on Train, and build sliding windows."""
    data_dir = ctx.data_dir
    prep_dir = ctx.preprocessing_dir

    if policy is None:
        policy = create_default_policy(findings_hash=manifest.manifest_hash, approved=True, action="no_op")

    cleaned_df, change_log = apply_policy(df, policy, manifest)

    # Save data artifacts
    cleaned_csv_path = data_dir / "cleaned.csv"
    cleaned_df.to_csv(cleaned_csv_path)
    write_json(data_dir / "split_manifest.json", manifest.to_dict())
    if not change_log.empty:
        change_log.to_csv(data_dir / "cleaning_change_log.csv")

    # Extract causal features
    feats = build_features(cleaned_df, target_col=cfg.data.target_col)
    write_json(data_dir / "feature_spec.json", {
        "features": list(feats.columns),
        "target": cfg.data.target_col,
        "dtype": "float32",
        "causal": True
    })

    # Fit scaler strictly on Train
    t_start, t_end = manifest.train_indices
    train_close = feats[cfg.data.target_col].iloc[t_start:t_end]
    train_idx = feats.index[t_start:t_end]

    scaler = fit_scaler(train_close, train_idx, manifest)
    scaler.to_json(prep_dir / "scaler.json")

    # Scale series
    scaled_series = scaler.transform(feats[cfg.data.target_col].values)

    # Build windows
    train_ws = make_windows(scaled_series, feats.index, manifest, "train", cfg.data.lookback, cfg.data.horizon)
    val_ws = make_windows(scaled_series, feats.index, manifest, "val", cfg.data.lookback, cfg.data.horizon)
    test_ws = make_windows(scaled_series, feats.index, manifest, "test", cfg.data.lookback, cfg.data.horizon)

    logger.info("Preprocessing complete: Train=%d, Val=%d, Test=%d windows", len(train_ws), len(val_ws), len(test_ws))
    return train_ws, val_ws, test_ws, scaler
