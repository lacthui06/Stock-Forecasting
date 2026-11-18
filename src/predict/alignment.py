"""Forecast cohort alignment and prediction table construction.

Adheres strictly to DESIGN.md Section 5.5 and Section 6 (Acceptance Criteria E05, E09):
- Unifies origin and target date cohorts across all comparative models.
- Builds standardized long-format prediction tables for visualization and residual analysis.
"""

from typing import List, Sequence
import numpy as np
import pandas as pd

from src.datasets.scaling import ScalerState
from src.datasets.windows import WindowSet
from src.utils.errors import ShapeError


def build_prediction_table(
    window_set: WindowSet,
    y_pred_scaled: np.ndarray,
    scaler: ScalerState,
    model_name: str,
    forecast_method: str = "direct",
) -> pd.DataFrame:
    """Build a standardized long-format DataFrame of multi-step predictions.
    
    Parameters
    ----------
    window_set : WindowSet
        Source window set containing original dates and ground truth targets.
    y_pred_scaled : np.ndarray
        Predicted values in MinMax-scaled domain (shape: N, H).
    scaler : ScalerState
        Fitted scaler used to inverse transform predictions and targets to USD.
    model_name : str
        Identifier of the forecasting model.
    forecast_method : str
        Forecasting methodology ('direct', 'recursive', or 'baseline').
        
    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns:
        ['origin_date', 'target_date', 'step', 'y_true_usd', 'y_pred_usd',
         'error_usd', 'abs_error_usd', 'model_name', 'forecast_method', 'split']
    """
    yp_s = np.asarray(y_pred_scaled, dtype=np.float32)
    yt_s = np.asarray(window_set.Y, dtype=np.float32)

    if yp_s.shape != yt_s.shape:
        raise ShapeError(
            expected=f"y_pred_scaled shape {yt_s.shape}",
            actual=f"y_pred_scaled shape {yp_s.shape}",
            message=f"Prediction shape {yp_s.shape} does not match targets {yt_s.shape}",
        )

    N, H = yp_s.shape
    y_pred_usd = scaler.inverse_transform(yp_s)
    y_true_usd = scaler.inverse_transform(yt_s)

    rows = []
    origins = window_set.origin_date
    target_dates = window_set.target_dates

    for i in range(N):
        orig_d = str(pd.Timestamp(origins[i]).date())
        for step_idx in range(H):
            tgt_d = str(pd.Timestamp(target_dates[i, step_idx]).date())
            true_val = float(y_true_usd[i, step_idx])
            pred_val = float(y_pred_usd[i, step_idx])
            err = true_val - pred_val

            rows.append({
                "origin_date": orig_d,
                "target_date": tgt_d,
                "step": step_idx + 1,
                "y_true_usd": true_val,
                "y_pred_usd": pred_val,
                "error_usd": err,
                "abs_error_usd": abs(err),
                "model_name": model_name,
                "forecast_method": forecast_method,
                "split": window_set.split,
            })

    return pd.DataFrame(rows)


def assert_common_cohort(cohorts: Sequence[pd.DataFrame]) -> None:
    """Verify that all compared model prediction tables share the exact same evaluation cohort.
    
    Checks that every model shares identical (origin_date, target_date, step) tuples (R-10).
    """
    if len(cohorts) <= 1:
        return

    base_cohort = cohorts[0][["origin_date", "target_date", "step"]].reset_index(drop=True)
    base_model = cohorts[0]["model_name"].iloc[0] if "model_name" in cohorts[0].columns else "Model 0"

    for idx, other in enumerate(cohorts[1:], start=1):
        other_cohort = other[["origin_date", "target_date", "step"]].reset_index(drop=True)
        other_model = other["model_name"].iloc[0] if "model_name" in other.columns else f"Model {idx}"

        if len(base_cohort) != len(other_cohort):
            raise ShapeError(
                expected=f"{len(base_cohort)} predictions from {base_model}",
                actual=f"{len(other_cohort)} predictions from {other_model}",
                message=f"Cohort mismatch between {base_model} and {other_model}: sample counts differ",
            )

        if not base_cohort.equals(other_cohort):
            raise ValueError(
                f"Cohort alignment mismatch between {base_model} and {other_model}. Forecast origins or target dates diverge."
            )
