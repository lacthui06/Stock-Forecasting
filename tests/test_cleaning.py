"""Unit tests for src/datasets/cleaning.py (Review Policy and Cleaning)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.datasets.cleaning import apply_policy, create_default_policy, load_approved_policy, save_policy
from src.datasets.features import build_features, build_quantitative_features
from src.datasets.schema import ReviewPolicy, SplitManifest
from src.utils.errors import ReviewRequiredError


def make_dummy_manifest() -> SplitManifest:
    return SplitManifest(
        train_indices=(0, 70),
        val_indices=(70, 85),
        test_indices=(85, 100),
        train_dates=("2023-01-01", "2023-03-11"),
        val_dates=("2023-03-12", "2023-03-26"),
        test_dates=("2023-03-27", "2023-04-10"),
        train_count=70,
        val_count=15,
        test_count=15,
        total_count=100,
        ratios=(0.7, 0.15, 0.15),
        manifest_hash="dummy_hash_123"
    )


def test_default_policy_creation_and_save_load(tmp_path: Path):
    manifest = make_dummy_manifest()
    findings_hash = "abc123hash"
    policy = create_default_policy(findings_hash=findings_hash, approved=True, action="no_op")

    policy_file = tmp_path / "policy.yaml"
    save_policy(policy, policy_file)
    assert policy_file.exists()

    loaded = load_approved_policy(policy_file, findings_hash=findings_hash)
    assert loaded.approved is True
    assert loaded.action == "no_op"
    assert loaded.findings_hash == findings_hash


def test_unapproved_policy_raises_review_required(tmp_path: Path):
    policy = ReviewPolicy(
        findings_hash="hash1",
        approved=False,
        approved_by="unapproved",
        action="no_op"
    )
    p_path = tmp_path / "unapproved.json"
    save_policy(policy, p_path)

    with pytest.raises(ReviewRequiredError, match="not approved"):
        load_approved_policy(p_path, findings_hash="hash1")


def test_mismatched_hash_raises_review_required(tmp_path: Path):
    policy = ReviewPolicy(
        findings_hash="old_hash",
        approved=True,
        approved_by="curator",
        action="no_op"
    )
    p_path = tmp_path / "policy.json"
    save_policy(policy, p_path)

    with pytest.raises(ReviewRequiredError, match="findings_hash mismatch"):
        load_approved_policy(p_path, findings_hash="new_hash")


def test_missing_policy_file_raises_review_required(tmp_path: Path):
    missing_file = tmp_path / "non_existent_policy.yaml"
    with pytest.raises(ReviewRequiredError, match="not found"):
        load_approved_policy(missing_file, findings_hash="any")


def test_apply_policy_no_op_and_clip():
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    prices = np.linspace(100.0, 200.0, 100)
    # Add an extreme outlier in test set
    prices[90] = 9999.0

    df = pd.DataFrame({"Close": prices}, index=dates)
    manifest = make_dummy_manifest()

    # 1. No-op policy
    policy_noop = ReviewPolicy(findings_hash="h1", approved=True, approved_by="user", action="no_op")
    cleaned_noop, change_log_noop = apply_policy(df, policy_noop, manifest)
    assert len(cleaned_noop) == len(df)
    assert len(change_log_noop) == 0
    assert cleaned_noop["Close"].iloc[90] == 9999.0

    # 2. Outlier clip policy using train statistics
    policy_clip = ReviewPolicy(
        findings_hash="h1",
        approved=True,
        approved_by="user",
        action="clip_outliers",
        rules={"target_col": "Close"}
    )
    cleaned_clip, change_log_clip = apply_policy(df, policy_clip, manifest)
    assert len(cleaned_clip) == len(df)
    # The extreme test value at 90 should be clipped based on train IQR
    assert cleaned_clip["Close"].iloc[90] < 500.0
    assert len(change_log_clip) >= 1


def test_build_quantitative_features():
    dates = pd.date_range("2023-01-01", periods=50, freq="D")
    df = pd.DataFrame({
        "Open": np.linspace(100, 150, 50),
        "High": np.linspace(105, 155, 50),
        "Low": np.linspace(95, 145, 50),
        "Close": np.linspace(102, 152, 50),
        "Volume": np.full(50, 1000000.0),
    }, index=dates)

    q_feat = build_quantitative_features(df)
    assert q_feat.shape == (50, 4)
    expected_cols = ["log_return", "intraday_spread", "volume_ratio", "trend_dist_ma20"]
    assert list(q_feat.columns) == expected_cols
    assert np.all(np.isfinite(q_feat.values))

    q_feat_full = build_quantitative_features(df, reduced=False)
    assert q_feat_full.shape == (50, 6)
    expected_full_cols = ["log_return", "intraday_body", "intraday_spread", "volume_ratio", "rsi_14_norm", "trend_dist_ma20"]
    for col in expected_full_cols:
        assert col in q_feat_full.columns
    assert np.all(np.isfinite(q_feat_full.values))
