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

    @property
    def overall_metrics(self) -> RegressionMetrics:
        return self.metrics["overall"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "split": self.split,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "num_predictions": len(self.predictions_df),
        }


def predict_window_set(
    model: Union[nn.Module, LinearRegressionBaseline, ArimaBaseline],
    window_set: WindowSet,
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
        dev = device if device is not None else select_device("auto")
        model.to(dev)
        model.eval()

        X_tensor = torch.from_numpy(window_set.X).float()
        ds = TensorDataset(X_tensor)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        preds_list = []
        with torch.no_grad():
            for (bx,) in loader:
                bx = bx.to(dev)
                out = model(bx)
                preds_list.append(out.cpu().numpy())

        return np.vstack(preds_list).astype(np.float32)

    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def evaluate_model(
    model: Union[nn.Module, LinearRegressionBaseline, ArimaBaseline],
    window_set: WindowSet,
    scaler: ScalerState,
    model_name: str,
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
    batch_size : int
        Inference batch size.
    device : Optional[torch.device]
        Target device for PyTorch inference.
        
    Returns
    -------
    ForecastResult
        Complete evaluation artifact containing prediction table and metric breakdown.
    """
    logger.info("Evaluating model '%s' on split '%s' (%d windows)...", model_name, window_set.split, len(window_set))

    # 1. Scaled predictions
    y_pred_scaled = predict_window_set(model, window_set, batch_size=batch_size, device=device)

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
    )

    overall = metrics["overall"]
    logger.info(
        "Evaluation summary for '%s' (%s): RMSE=$%.3f | MAE=$%.3f | MAPE=%.2f%% | R2=%.4f | DA=%.2f%%",
        model_name,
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
    )
