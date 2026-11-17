"""Human review policy loading and approved data cleaning for StockVision.

Strictly adheres to DD-04 and E02:
- Cleaning operations cannot execute without an explicitly approved policy.
- Any statistical threshold (such as IQR outlier bounds) must be derived
  STRICTLY from the Train partition to prevent lookahead leakage.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.datasets.schema import QualityReport, ReviewPolicy, SplitManifest
from src.utils.errors import DataQualityError, ReviewRequiredError
from src.utils.io import read_json, read_yaml, relpath_str, write_json, write_yaml
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def create_default_policy(findings_hash: str, approved: bool = True, approved_by: str = "human_curator", action: str = "no_op") -> ReviewPolicy:
    """Create a baseline ReviewPolicy for datasets passing initial validation."""
    return ReviewPolicy(
        findings_hash=findings_hash,
        approved=approved,
        approved_by=approved_by,
        action=action,
        rules={}
    )


def save_policy(policy: ReviewPolicy, path: Union[str, Path]) -> None:
    """Save policy as YAML or JSON."""
    p = Path(path)
    data = policy.to_dict()
    if p.suffix in (".yaml", ".yml"):
        write_yaml(p, data)
    else:
        write_json(p, data)
    logger.info("Saved review policy to %s (approved=%s, action=%s)", relpath_str(p), policy.approved, policy.action)


def load_approved_policy(path: Union[str, Path], findings_hash: str) -> ReviewPolicy:
    """Load and verify an approved ReviewPolicy against expected findings hash.

    Raises:
        ReviewRequiredError: If policy file is missing, not approved,
                             or has a hash mismatch.
    """
    p = Path(path)
    if not p.exists():
        raise ReviewRequiredError(
            f"Review policy file not found at '{relpath_str(p)}'. Human review is required before preprocessing."
        )

    if p.suffix in (".yaml", ".yml"):
        data = read_yaml(p)
    else:
        data = read_json(p)

    policy = ReviewPolicy.from_dict(data)

    if not policy.approved:
        raise ReviewRequiredError(
            f"Review policy at '{relpath_str(p)}' is not approved (approved={policy.approved}). Human approval required."
        )

    if policy.findings_hash != findings_hash:
        raise ReviewRequiredError(
            f"Policy findings_hash mismatch! Expected '{findings_hash}', found '{policy.findings_hash}'. "
            "Data may have changed since review."
        )

    logger.info("Successfully loaded approved policy from %s (action=%s)", relpath_str(p), policy.action)
    return policy


def apply_policy(
    df: pd.DataFrame,
    policy: ReviewPolicy,
    manifest: SplitManifest
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply approved cleaning rules to dataset.

    Args:
        df: Raw price DataFrame.
        policy: Approved ReviewPolicy.
        manifest: Locked SplitManifest (used to bound any statistical calculations to Train only).

    Returns:
        Tuple of (cleaned_df, change_log_df).
    """
    if not policy.approved:
        raise ReviewRequiredError("Cannot apply unapproved cleaning policy.")

    change_records = []
    cleaned = df.copy()

    action = policy.action.lower()

    if action in ("no_op", "keep_all", "pass"):
        logger.info("Applied policy action: %s (no modifications applied)", action)
        change_log = pd.DataFrame(columns=["date", "column", "action", "old_value", "new_value", "reason"])
        return cleaned, change_log

    # If policy drops specific dates
    dates_to_drop = policy.rules.get("drop_dates", [])
    if dates_to_drop:
        date_set = set(pd.to_datetime(dates_to_drop))
        mask = cleaned.index.isin(date_set)
        for dt in cleaned.index[mask]:
            change_records.append({
                "date": str(dt.date()),
                "column": "ALL",
                "action": "drop_row",
                "old_value": "present",
                "new_value": "dropped",
                "reason": "Policy explicitly instructed to drop date"
            })
        cleaned = cleaned[~mask]
        logger.info("Dropped %d rows specified by policy drop_dates", len(change_records))

    # If policy handles train-derived IQR outlier clipping
    if action == "clip_outliers":
        col = policy.rules.get("target_col", "Close")
        train_start, train_end = manifest.train_indices
        train_data = df.iloc[train_start:train_end][col]

        q25 = float(train_data.quantile(0.25))
        q75 = float(train_data.quantile(0.75))
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr

        # Clip using train statistics ONLY
        for dt, val in cleaned[col].items():
            if val < lower_bound or val > upper_bound:
                clipped_val = float(np.clip(val, lower_bound, upper_bound))
                change_records.append({
                    "date": str(pd.to_datetime(dt).date()),
                    "column": col,
                    "action": "clip",
                    "old_value": float(val),
                    "new_value": clipped_val,
                    "reason": f"Train IQR bound [{lower_bound:.2f}, {upper_bound:.2f}]"
                })
        cleaned[col] = cleaned[col].clip(lower=lower_bound, upper=upper_bound)

    change_log = pd.DataFrame(change_records)
    if change_log.empty:
        change_log = pd.DataFrame(columns=["date", "column", "action", "old_value", "new_value", "reason"])

    logger.info("Cleaning complete. Total modifications: %d", len(change_log))
    return cleaned, change_log
