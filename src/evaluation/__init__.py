"""StockVision Evaluation Package."""

from src.evaluation.metrics import (
    RegressionMetrics,
    calculate_metrics,
    calculate_multistep_metrics,
    metrics_to_dataframe,
)
from src.evaluation.plots import (
    plot_error_by_step,
    plot_loss_curves,
    plot_model_comparison_bar,
    plot_multistep_trajectories,
    plot_residual_distribution,
    plot_test_actual_vs_predicted_series,
)

__all__ = [
    "RegressionMetrics",
    "calculate_metrics",
    "calculate_multistep_metrics",
    "metrics_to_dataframe",
    "plot_error_by_step",
    "plot_loss_curves",
    "plot_model_comparison_bar",
    "plot_multistep_trajectories",
    "plot_residual_distribution",
    "plot_test_actual_vs_predicted_series",
]
