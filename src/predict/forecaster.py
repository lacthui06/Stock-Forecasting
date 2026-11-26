"""Inference orchestration and evaluation engine for StockVision.

Adheres strictly to DESIGN.md Section 5.5 and Section 6:
- Accepts PyTorch models, LinearRegressionBaseline, or ArimaBaseline.
- Generates predictions across sliding window batches.
- Performs inverse scaling to USD.
- Computes comprehensive per-step and aggregate regression metrics.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.scaling import ScalerState
from src.datasets.windows import WindowSet
from src.evaluation.metrics import RegressionMetrics, calculate_multistep_metrics
from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.predict.alignment import build_prediction_table
from src.training.runtime import select_device
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ForecastResult:
    """Encapsulates model predictions, tables, and calculated metrics."""
    model_name: str
    split: str
    predictions_df: pd.DataFrame
    metrics: Dict[str, RegressionMetrics]
    y_pred_scaled: np.ndarray
    y_pred_usd: np.ndarray
    y_true_usd: np.ndarray
    forecast_method: str = "direct"

    @property
    def overall_metrics(self) -> RegressionMetrics:
        return self.metrics["overall"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "split": self.split,
            "forecast_method": self.forecast_method,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "num_predictions": len(self.predictions_df),
        }


def forecast_direct(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Generate multi-step direct predictions from a PyTorch model.
    
    Parameters
    ----------
    model : nn.Module
        Neural forecaster with output shape (Batch, horizon).
    X : np.ndarray
        Input array of shape (N, Lookback, 1).
    batch_size : int
        Inference mini-batch size.
    device : Optional[torch.device]
        Target compute device.
        
    Returns
    -------
    np.ndarray
        Direct predictions of shape (N, horizon) with dtype float32.
    """
    dev = device if device is not None else select_device("auto")
    model.to(dev)
    model.eval()

    X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    ds = TensorDataset(X_tensor)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    preds_list = []
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(dev)
            out = model(bx)
            preds_list.append(out.cpu().numpy())

    return np.vstack(preds_list).astype(np.float32)


def forecast_recursive(
    model_single: nn.Module,
    X: np.ndarray,
    steps: int = 5,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
    *,
    logreturn_scaler: Optional[ScalerState] = None,
) -> np.ndarray:
    """Generate multi-step predictions via autoregressive recursive rollout.
    
    Strictly adheres to Acceptance Criteria E08 (Anti-leakage):
    - Rolls forward sequentially: at step h, appends model prediction y_hat_{t+h}
      to the lookback window, discarding the oldest observation.
    - Strictly never reads, queries, or accesses future actual values.
    
    Parameters
    ----------
    model_single : nn.Module
        Single-step neural forecaster (output horizon = 1).
    X : np.ndarray
        Initial lookback tensor of shape (N, Lookback, 1).
    steps : int
        Number of steps to roll out recursively (default: 5).
    batch_size : int
        Inference mini-batch size.
    device : Optional[torch.device]
        Target compute device.
        
    Returns
    -------
    np.ndarray
        Recursive predictions of shape (N, steps) with dtype float32.
    """
    dev = device if device is not None else select_device("auto")
    model_single.to(dev)
    model_single.eval()

    X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    ds = TensorDataset(X_tensor)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    batch_preds = []
    with torch.no_grad():
        for (bx,) in loader:
            curr_x = bx.to(dev)  # shape: (B, Lookback, 1)
            step_outs = []
            for _ in range(steps):
                out = model_single(curr_x)  # shape: (B, 1)
                if logreturn_scaler is not None:
                    scaler = logreturn_scaler
                    origin = (curr_x[:, -1, :] - scaler.min_) / scaler.scale_
                    close = origin * out.exp()
                    if not torch.isfinite(close).all() or (close <= 0).any():
                        raise ValueError("Invalid Close in recursive log-return forecast.")
                    out = close * scaler.scale_ + scaler.min_
                step_outs.append(out)
                # Roll window: shift by 1, drop oldest, append prediction
                curr_x = torch.cat([curr_x[:, 1:, :], out.unsqueeze(1)], dim=1)

            pred_b = torch.cat(step_outs, dim=1).cpu().numpy()
            batch_preds.append(pred_b)

    return np.vstack(batch_preds).astype(np.float32)


def predict_window_set(
    model: Union[nn.Module, LinearRegressionBaseline, ArimaBaseline],
    window_set: WindowSet,
    method: str = "direct",
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Generate multi-step predictions for an entire WindowSet.
    
    Parameters
    ----------
    model : Union[nn.Module, LinearRegressionBaseline, ArimaBaseline]
        Trained model instance.
    window_set : WindowSet
        Evaluation window set.
    method : str
        Forecasting method: 'direct' or 'recursive'.
    batch_size : int
        Batch size for PyTorch neural inference.
    device : Optional[torch.device]
        Compute device for neural inference.
        
    Returns
    -------
    np.ndarray
        Predicted values in scaled domain with shape (N, horizon) and dtype float32.
    """
    if isinstance(model, (LinearRegressionBaseline, ArimaBaseline)):
        preds = model.predict(window_set.X)
        return np.asarray(preds, dtype=np.float32)

    if isinstance(model, nn.Module):
        if method == "recursive":
            return forecast_recursive(
                model_single=model,
                X=window_set.X,
                steps=window_set.horizon,
                batch_size=batch_size,
                device=device,
            )
        return forecast_direct(
            model=model,
            X=window_set.X,
            batch_size=batch_size,
            device=device,
        )

    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def evaluate_model(
    model: Union[nn.Module, LinearRegressionBaseline, ArimaBaseline],
    window_set: WindowSet,
    scaler: ScalerState,
    model_name: str,
    forecast_method: str = "direct",
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> ForecastResult:
    """Run full evaluation: prediction, USD inverse transform, and metric calculation.
    
    Parameters
    ----------
    model : Union[nn.Module, LinearRegressionBaseline, ArimaBaseline]
        Model under evaluation.
    window_set : WindowSet
        Evaluation slice (e.g. Val or Test).
    scaler : ScalerState
        Fitted scaler from Train partition.
    model_name : str
        Human-readable name of model.
    forecast_method : str
        Forecasting methodology ('direct', 'recursive', or 'baseline').
    batch_size : int
        Inference batch size.
    device : Optional[torch.device]
        Target device for PyTorch inference.
        
    Returns
    -------
    ForecastResult
        Complete evaluation artifact containing prediction table and metric breakdown.
    """
    logger.info(
        "Evaluating model '%s' (method=%s) on split '%s' (%d windows)...",
        model_name, forecast_method, window_set.split, len(window_set)
    )

    # 1. Scaled predictions
    y_pred_scaled = predict_window_set(
        model=model,
        window_set=window_set,
        method=forecast_method,
        batch_size=batch_size,
        device=device,
    )
    return score_predictions(window_set, scaler, model_name, y_pred_scaled, forecast_method)


def score_predictions(
    window_set: WindowSet,
    scaler: ScalerState,
    model_name: str,
    y_pred_scaled: np.ndarray,
    forecast_method: str,
) -> ForecastResult:
    """Score predictions expressed as scaled Close on the original target dates."""
    # 2. Inverse scale to USD
    y_pred_usd = scaler.inverse_transform(y_pred_scaled)
    y_true_usd = scaler.inverse_transform(window_set.Y)

    # Origin price in USD (last observation in lookback sequence)
    y_origin_scaled = window_set.X[:, -1, 0]
    y_origin_usd = scaler.inverse_transform(y_origin_scaled)

    # 3. Calculate metrics
    metrics = calculate_multistep_metrics(
        y_true=y_true_usd,
        y_pred=y_pred_usd,
        y_origins=y_origin_usd,
    )

    # 4. Long prediction DataFrame
    pred_df = build_prediction_table(
        window_set=window_set,
        y_pred_scaled=y_pred_scaled,
        scaler=scaler,
        model_name=model_name,
        forecast_method=forecast_method,
    )

    overall = metrics["overall"]
    logger.info(
        "Evaluation summary for '%s' [%s] (%s): RMSE=$%.3f | MAE=$%.3f | MAPE=%.2f%% | R2=%.4f | DA=%.2f%%",
        model_name,
        forecast_method,
        window_set.split,
        overall.rmse,
        overall.mae,
        overall.mape,
        overall.r2,
        overall.directional_accuracy or 0.0,
    )

    return ForecastResult(
        model_name=model_name,
        split=window_set.split,
        predictions_df=pred_df,
        metrics=metrics,
        y_pred_scaled=y_pred_scaled,
        y_pred_usd=y_pred_usd,
        y_true_usd=y_true_usd,
        forecast_method=forecast_method,
    )


def rollout_linear_recursive(
    lr_h1: LinearRegressionBaseline,
    windows_price: np.ndarray,
    tr_mean: float,
    tr_std: float,
    steps: int,
) -> np.ndarray:
    """Iterative H-step recursive rollout using a trained H=1 LinearRegressionBaseline.

    At each step, drops the oldest price and appends the newly predicted price
    so step h+1 predicts from (L-1 older prices + 1 predicted price).
    """
    arr = np.asarray(windows_price, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_samples, _ = arr.shape
    buf = arr.copy()
    out = np.zeros((n_samples, steps), dtype=np.float64)

    for s_idx in range(steps):
        x_scaled = (buf - tr_mean) / tr_std
        next_p = lr_h1.predict(x_scaled).ravel()[:n_samples].astype(np.float64) * tr_std + tr_mean
        out[:, s_idx] = next_p
        buf = np.concatenate([buf[:, 1:], next_p[:, np.newaxis]], axis=1)

    return out


def rollout_torch_logreturn_recursive(
    model_h1: nn.Module,
    windows_price: np.ndarray,
    steps: int,
) -> np.ndarray:
    """Iterative H-step recursive rollout on log-returns for H=1 LSTM/1D-CNN checkpoints."""
    arr = np.asarray(windows_price, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_samples, _ = arr.shape
    buf_ret = np.log(arr[:, 1:] / arr[:, :-1])
    cur_price = arr[:, -1].copy()
    out = np.zeros((n_samples, steps), dtype=np.float64)

    model_h1.eval()
    with torch.no_grad():
        for s_idx in range(steps):
            t_in = torch.from_numpy(buf_ret[:, :, np.newaxis]).float()
            pred_ret = model_h1(t_in).cpu().numpy().ravel()[:n_samples].astype(np.float64)
            next_p = cur_price * np.exp(pred_ret)
            out[:, s_idx] = next_p
            cur_price = next_p
            buf_ret = np.concatenate([buf_ret[:, 1:], pred_ret[:, np.newaxis]], axis=1)

    return out
