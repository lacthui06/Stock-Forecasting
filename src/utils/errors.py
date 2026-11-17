"""StockVision Custom Exception Hierarchy.

All exceptions inherit from StockVisionError according to DESIGN.md Section 5.6.
"""

from typing import Any, Optional


class StockVisionError(Exception):
    """Base exception for all StockVision errors."""
    pass


class ConfigError(StockVisionError):
    """Raised when configuration validation fails (split ratio, lookback, horizon, etc.)."""
    pass


class DataSourceError(StockVisionError):
    """Raised when data retrieval from external sources (e.g., yfinance) fails or returns empty."""
    pass


class SchemaMismatchError(StockVisionError):
    """Raised when incoming dataset lacks required columns or has invalid schema."""
    pass


class DataQualityError(StockVisionError):
    """Raised when raw or processed data violates quality rules (Close <= 0, duplicates, etc.)."""
    pass


class ReviewRequiredError(StockVisionError):
    """Raised when an operation requires prior human review/policy approval before proceeding."""
    pass


class InsufficientSamplesError(StockVisionError):
    """Raised when there are not enough rows to build sequences or satisfy split requirements."""
    pass


class LeakageError(StockVisionError):
    """Raised when data leakage invariants are violated (e.g., target crossing split boundary, scaler fit on val/test)."""
    pass


# Alias for backward-compatibility with skill references
DataLeakageError = LeakageError


class NonFiniteLossError(StockVisionError):
    """Raised when training loss produces NaN or Inf values."""
    pass


class ArtifactMissingError(StockVisionError):
    """Raised when expected artifacts (checkpoints, scalers, reports) are not found on disk."""
    pass


class ShapeError(StockVisionError):
    """Raised when tensor or dataframe shapes do not match the expected contract."""
    def __init__(self, expected: Any, actual: Any, message: Optional[str] = None):
        msg = message or f"Shape mismatch: expected {expected}, got {actual}"
        super().__init__(msg)
        self.expected = expected
        self.actual = actual


class ModelNotFittedError(StockVisionError):
    """Raised when attempting inference or transform on an un-fitted model or scaler."""
    pass


class ConvergenceError(StockVisionError):
    """Raised when an iterative optimization or ARIMA fit fails to converge."""
    pass


class BudgetExceededError(StockVisionError):
    """Raised when an Optuna hyperparameter tuning budget (trials or epochs) is exceeded."""
    pass

