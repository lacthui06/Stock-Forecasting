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
