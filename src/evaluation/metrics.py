"""Time-Series Regression Evaluation Metrics for StockVision.

Adheres strictly to DESIGN.md Section 5.5, Section 6 (Acceptance Criteria E06),
and walkthrough.md §1.3:
- RMSE (Root Mean Squared Error) in USD
- MAE (Mean Absolute Error) in USD
- MAPE (Mean Absolute Percentage Error) in %
- R^2 (Coefficient of Determination)
- Directional Accuracy (Trend alignment) in %
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.utils.errors import ShapeError


@dataclass(frozen=True)
class RegressionMetrics:
    """Encapsulates all evaluation metrics for a single prediction slice."""
    rmse: float
    mae: float
    mape: float
    r2: float
    directional_accuracy: Optional[float] = None
    count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rmse": float(self.rmse),
            "mae": float(self.mae),
            "mape": float(self.mape),
            "r2": float(self.r2),
            "directional_accuracy": float(self.directional_accuracy) if self.directional_accuracy is not None else None,
            "count": int(self.count),
        }


def calculate_metrics(
    y_true: Union[np.ndarray, pd.Series, List[float]],
    y_pred: Union[np.ndarray, pd.Series, List[float]],
    y_origin: Optional[Union[np.ndarray, pd.Series, List[float]]] = None,
    eps: float = 1e-8,
) -> RegressionMetrics:
    """Compute regression metrics between true and predicted targets.
    
    Parameters
    ----------
    y_true : array-like
        Ground truth prices in USD.
    y_pred : array-like
        Predicted prices in USD.
    y_origin : Optional[array-like]
        Price at forecast origin t, used to calculate directional trend accuracy.
    eps : float
        Small positive constant to prevent division by zero in MAPE.
        
    Returns
    -------
    RegressionMetrics
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    if len(yt) != len(yp):
        raise ShapeError(
            expected=f"y_pred shape {yt.shape}",
            actual=f"y_pred shape {yp.shape}",
            message=f"Length mismatch: y_true has {len(yt)} items but y_pred has {len(yp)} items",
        )

    if len(yt) == 0:
        raise ValueError("Cannot calculate metrics on empty arrays.")

    # 1. MAE
    diff = yt - yp
    mae = float(np.mean(np.abs(diff)))

    # 2. RMSE
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    # 3. MAPE (%)
    denom = np.where(np.abs(yt) < eps, eps, np.abs(yt))
    mape = float(np.mean(np.abs(diff) / denom) * 100.0)

    # 4. R^2 Score
    ss_res = np.sum(diff ** 2)
    mean_yt = np.mean(yt)
    ss_tot = np.sum((yt - mean_yt) ** 2)

    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    # 5. Directional Accuracy (%)
    da: Optional[float] = None
    if y_origin is not None:
        yo = np.asarray(y_origin, dtype=np.float64).ravel()
        if len(yo) == len(yt):
            actual_dir = np.sign(yt - yo)
            pred_dir = np.sign(yp - yo)
            # Both zero or same sign is considered correct direction
            correct = np.equal(actual_dir, pred_dir)
            da = float(np.mean(correct) * 100.0)
    elif len(yt) > 1:
        # Sequential step-to-step directional accuracy when no origin is provided
        actual_step_dir = np.sign(yt[1:] - yt[:-1])
        pred_step_dir = np.sign(yp[1:] - yp[:-1])
        da = float(np.mean(np.equal(actual_step_dir, pred_step_dir)) * 100.0)

    return RegressionMetrics(
        rmse=rmse,
        mae=mae,
        mape=mape,
        r2=r2,
        directional_accuracy=da,
        count=len(yt),
    )


def calculate_multistep_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_origins: Optional[np.ndarray] = None,
) -> Dict[str, RegressionMetrics]:
    """Calculate multi-step metrics broken down by horizon step (1..H) and overall aggregate.
    
    Parameters
    ----------
    y_true : np.ndarray
        Shape (N, H) ground truth prices.
    y_pred : np.ndarray
        Shape (N, H) predicted prices.
    y_origins : Optional[np.ndarray]
        Shape (N,) price at origin t for each sample.
        
    Returns
    -------
    Dict[str, RegressionMetrics]
        Keys: 'step_1', 'step_2', ..., 'step_H', and 'overall'.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if yt.ndim == 1:
        yt = yt.reshape(-1, 1)
    if yp.ndim == 1:
        yp = yp.reshape(-1, 1)

    if yt.shape != yp.shape:
        raise ShapeError(
            expected=f"y_pred shape {yt.shape}",
            actual=f"y_pred shape {yp.shape}",
            message=f"Multi-step shape mismatch: {yt.shape} vs {yp.shape}",
        )

    N, H = yt.shape
    results: Dict[str, RegressionMetrics] = {}

    yo_arr = np.asarray(y_origins, dtype=np.float64).ravel() if y_origins is not None else None

    # Step-by-step metrics
    for step_idx in range(H):
        step_label = f"step_{step_idx + 1}"
        results[step_label] = calculate_metrics(
            y_true=yt[:, step_idx],
            y_pred=yp[:, step_idx],
            y_origin=yo_arr,
        )

    # Overall aggregate metrics across all N * H predictions
    results["overall"] = calculate_metrics(
        y_true=yt.ravel(),
        y_pred=yp.ravel(),
        y_origin=np.repeat(yo_arr, H) if yo_arr is not None else None,
    )

    return results


def metrics_to_dataframe(metrics_dict: Dict[str, RegressionMetrics]) -> pd.DataFrame:
    """Format metrics dictionary into a clean pandas DataFrame."""
    rows = []
    for step_name, m in metrics_dict.items():
        rows.append({
            "Horizon Step": step_name.replace("_", " ").title(),
            "RMSE ($)": round(m.rmse, 3),
            "MAE ($)": round(m.mae, 3),
            "MAPE (%)": round(m.mape, 2),
            "R² Score": round(m.r2, 4),
            "Directional Acc (%)": round(m.directional_accuracy, 2) if m.directional_accuracy is not None else "N/A",
            "N Samples": m.count,
        })
    return pd.DataFrame(rows)
