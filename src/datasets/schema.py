"""Shared dataclass definitions and contracts for StockVision datasets."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


@dataclass(frozen=True)
class Snapshot:
    """Metadata describing an immutable historical dataset snapshot."""
    snapshot_id: str
    path: str
    ticker: str
    actual_start: str
    actual_end: str
    retrieved_at_utc: str
    request_params: Dict[str, Any]
    checksum_sha256: str
    from_cache: bool
    row_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Snapshot":
        return cls(**data)


@dataclass(frozen=True)
class QualityIssue:
    """Individual data quality finding."""
    check: str
    date: str
    column: str
    value: Any
    severity: str  # 'error', 'warning', 'info'


@dataclass
class QualityReport:
    """Comprehensive data quality audit report."""
    issues: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["check", "date", "column", "value", "severity"]))
    summary: Dict[str, Any] = field(default_factory=dict)
    is_clean: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "is_clean": self.is_clean,
            "issues_count": len(self.issues),
            "issues": self.issues.to_dict(orient="records") if not self.issues.empty else []
        }


@dataclass(frozen=True)
class SplitManifest:
    """Defines time-based boundaries for Train / Validation / Test sets.

    Ensures zero data leakage and strict chronological order (train < val < test).
    """
    train_indices: Tuple[int, int]
    val_indices: Tuple[int, int]
    test_indices: Tuple[int, int]
    train_dates: Tuple[str, str]
    val_dates: Tuple[str, str]
    test_dates: Tuple[str, str]
    train_count: int
    val_count: int
    test_count: int
    total_count: int
    ratios: Tuple[float, float, float]
    manifest_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SplitManifest":
        return cls(
            train_indices=tuple(d["train_indices"]),  # type: ignore
            val_indices=tuple(d["val_indices"]),      # type: ignore
            test_indices=tuple(d["test_indices"]),    # type: ignore
            train_dates=tuple(d["train_dates"]),      # type: ignore
            val_dates=tuple(d["val_dates"]),          # type: ignore
            test_dates=tuple(d["test_dates"]),        # type: ignore
            train_count=d["train_count"],
            val_count=d["val_count"],
            test_count=d["test_count"],
            total_count=d["total_count"],
            ratios=tuple(d["ratios"]),                # type: ignore
            manifest_hash=d["manifest_hash"]
        )


@dataclass(frozen=True)
class ADFResult:
    """Result of Augmented Dickey-Fuller stationarity test."""
    test_statistic: float
    p_value: float
    used_lag: int
    n_obs: int
    critical_values: Dict[str, float]
    is_stationary: bool  # True if p_value < 0.05

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KPSSResult:
    """Result of KPSS stationarity test."""
    test_statistic: float
    p_value: float
    lags: int
    critical_values: Dict[str, float]
    is_stationary: bool  # True if p_value >= 0.05

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AutocorrResult:
    """Autocorrelation and Partial Autocorrelation analysis result."""
    lags: List[int]
    acf_values: List[float]
    pacf_values: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EDAReport:
    """Comprehensive Exploratory Data Analysis report executed on Train split only."""
    original_adf: ADFResult
    diff1_adf: ADFResult
    train_dates: Tuple[str, str]
    n_train: int
    descriptive_stats: Dict[str, Any]
    figures_generated: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_adf": self.original_adf.to_dict(),
            "diff1_adf": self.diff1_adf.to_dict(),
            "train_dates": list(self.train_dates),
            "n_train": self.n_train,
            "descriptive_stats": self.descriptive_stats,
            "figures_generated": self.figures_generated,
        }


@dataclass(frozen=True)
class ReviewPolicy:
    """Human-approved cleaning policy for raw data findings (DD-04, E02)."""
    findings_hash: str
    approved: bool
    approved_by: str
    action: str  # e.g., 'no_op', 'drop_invalid', 'clip_outliers'
    rules: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ReviewPolicy":
        return cls(**d)

