"""Publication-quality visualization engine for StockVision.

Strictly adheres to DESIGN.md Section 4.5 and the Project Visual Rules:
- All figures are full-width horizontal (14 inches wide, 300 DPI).
- Never cramped 2-column grids or 4-box layouts; stacked vertically.
- High-contrast, publication-grade styling with clear legends, units, and timestamps.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.io import ensure_dir, relpath_str
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Standard styling defaults
STYLE_COLORS = {
    "actual": "#111827",      # Slate black
    "arima": "#2563EB",       # Royal blue
    "lr": "#D97706",          # Amber
    "lstm_direct": "#DC2626", # Red
    "lstm_rec": "#F87171",    # Light red / coral
    "cnn_direct": "#059669",  # Emerald green
    "cnn_rec": "#34D399",     # Mint green
    "bilstm_direct": "#7C3AED", # Purple
    "bilstm_rec": "#A78BFA",    # Lavender
}


def plot_loss_curves(
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    model_name: str,
    output_path: Union[str, Path],
    best_epoch: Optional[int] = None,
    *,
    train_label: Optional[str] = None,
    validation_label: Optional[str] = None,
) -> Path:
    """Plot training and validation MSE loss curves across epochs (full-width horizontal)."""
    out_p = Path(output_path)
    ensure_dir(out_p.parent)

    epochs = np.arange(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    val_ax = ax.twinx() if validation_label else ax
    ax.plot(epochs, train_losses, label=train_label or "Train MSE Loss (Scaled)", color="#2563EB", linewidth=2.0)
    val_ax.plot(epochs, val_losses, label=validation_label or "Validation MSE Loss (Scaled)", color="#DC2626", linewidth=2.0, linestyle="--")

    if best_epoch is not None and 1 <= best_epoch <= len(val_losses):
        best_val = val_losses[best_epoch - 1]
        val_ax.scatter([best_epoch], [best_val], color="#059669", s=90, zorder=5, label=f"Best Checkpoint (Epoch {best_epoch}, Score={best_val:.6f})")
        ax.axvline(best_epoch, color="#059669", linestyle=":", alpha=0.7)

    ax.set_title(f"NVDA — Training & Validation Loss Progression | Model: {model_name}", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(train_label or "Mean Squared Error (Scaled Domain)", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    if validation_label:
        val_ax.set_ylabel(validation_label, fontsize=12)
        val_ax.legend(loc="upper right")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=11,
              loc="upper left" if validation_label else "upper right")

    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved loss curve plot to %s", relpath_str(out_p))
    return out_p


def plot_multistep_trajectories(
    origins: Sequence[str],
    actual_trajectories: np.ndarray,
    predicted_dict: Dict[str, np.ndarray],
    output_path: Union[str, Path],
    title: str = "NVDA Multi-Step 5-Day Forecast Trajectories",
    n_sample_origins: int = 5,
) -> Path:
    """Plot multi-step trajectory comparisons at selected forecast origins (full-width horizontal)."""
    out_p = Path(output_path)
    ensure_dir(out_p.parent)

    total_origins = len(origins)
    step_indices = np.linspace(0, total_origins - 1, min(n_sample_origins, total_origins), dtype=int)

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

    # Markers for each horizon step (1 to 5)
    steps = np.arange(1, actual_trajectories.shape[1] + 1)
    model_styles = {
        "ARIMA(5,1,0)": {"color": "#2563EB", "linestyle": "--", "marker": "s"},
        "LinearRegression": {"color": "#D97706", "linestyle": ":", "marker": "^"},
        "LSTM_Direct": {"color": "#DC2626", "linestyle": "-", "marker": "o"},
        "LSTM_Recursive": {"color": "#F87171", "linestyle": "--", "marker": "v"},
        "CNN_Direct": {"color": "#059669", "linestyle": "-", "marker": "D"},
        "CNN_Recursive": {"color": "#34D399", "linestyle": "--", "marker": "p"},
        "BiLSTM_Direct": {"color": "#7C3AED", "linestyle": "-", "marker": "P"},
        "BiLSTM_Recursive": {"color": "#A78BFA", "linestyle": "--", "marker": "X"},
    }

    # Plot sample origins
    for plot_idx, orig_idx in enumerate(step_indices):
        orig_label = origins[orig_idx]
        actual_vals = actual_trajectories[orig_idx]

        # Shift x coordinates along horizontal axis for visualization separation
        x_coords = steps + plot_idx * 7

        # Actual curve
        ax.plot(
            x_coords, actual_vals,
            color="#111827", linewidth=2.5, marker="o", markersize=6,
            label="Actual Ground Truth (USD)" if plot_idx == 0 else ""
        )

        # Predicted curves
        for m_name, preds_arr in predicted_dict.items():
            pred_vals = preds_arr[orig_idx]
            st = model_styles.get(m_name, {"color": "#6B7280", "linestyle": "-", "marker": "x"})
            ax.plot(
                x_coords, pred_vals,
                color=st["color"], linestyle=st["linestyle"], marker=st["marker"],
                markersize=5, linewidth=1.5,
                label=m_name if plot_idx == 0 else ""
            )

        # Annotate origin date
        ax.axvline(x_coords[0] - 0.5, color="#9CA3AF", linestyle=":", alpha=0.5)
        ax.text(x_coords[2], max(actual_vals) + 2.0, f"Origin: {orig_label}",
                ha="center", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F3F4F6", edgecolor="#D1D5DB", alpha=0.8))

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Forecast Horizon Step (Grouped by Origin Session)", fontsize=12)
    ax.set_ylabel("Stock Price (USD)", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5, loc="upper left", bbox_to_anchor=(1.01, 1))

    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved multi-step trajectory plot to %s", relpath_str(out_p))
    return out_p


def plot_error_by_step(
    step_metrics_df: pd.DataFrame,
    output_path: Union[str, Path],
    metric: str = "rmse",
    title: Optional[str] = None,
) -> Path:
    """Plot error progression across horizon steps 1 through 5 (full-width horizontal)."""
    out_p = Path(output_path)
    ensure_dir(out_p.parent)

    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)

    models = step_metrics_df["model_name"].unique()
    metric_upper = metric.upper()

    colors = ["#2563EB", "#D97706", "#DC2626", "#F87171", "#059669", "#34D399", "#7C3AED", "#A78BFA"]

    for idx, model in enumerate(models):
        sub_df = step_metrics_df[step_metrics_df["model_name"] == model].sort_values("step")
        c = colors[idx % len(colors)]
        ax.plot(
            sub_df["step"], sub_df[metric.lower()],
            label=model, marker="o", linewidth=2.0, markersize=6, color=c
        )

    ax.set_title(
        title or f"NVDA Multi-Step Error Growth by Horizon (Step 1 -> 5) | Metric: {metric_upper} (USD)",
        fontsize=14, fontweight="bold", pad=12
    )
    ax.set_xlabel("Forecast Horizon Step (Day h)", fontsize=12)
    ax.set_ylabel(f"{metric_upper} (USD)", fontsize=12)
    ax.set_xticks(step_metrics_df["step"].unique())
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))

    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved error by step plot to %s", relpath_str(out_p))
    return out_p


def plot_model_comparison_bar(
    summary_df: pd.DataFrame,
    output_path: Union[str, Path],
    metric: str = "mae",
    title: Optional[str] = None,
) -> Path:
    """Horizontal bar chart comparing models on a primary regression metric (full-width horizontal)."""
    out_p = Path(output_path)
    ensure_dir(out_p.parent)

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=300)

    sorted_df = summary_df.sort_values(metric.lower(), ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(sorted_df))

    # Highlight baselines in blue/amber, neural in emerald/purple/red
    bar_colors = []
    for name in sorted_df["model_name"]:
        if "ARIMA" in name:
            bar_colors.append("#2563EB")
        elif "Linear" in name:
            bar_colors.append("#D97706")
        elif "CNN" in name:
            bar_colors.append("#059669")
        elif "BiLSTM" in name:
            bar_colors.append("#7C3AED")
        else:
            bar_colors.append("#DC2626")

    bars = ax.barh(y_pos, sorted_df[metric.lower()], color=bar_colors, height=0.6, edgecolor="#374151", alpha=0.85)

    # Value labels on bars
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.15, bar.get_y() + bar.get_height() / 2,
            f"${width:.2f}" if "usd" in metric.lower() or metric.lower() in ("mae", "rmse") else f"{width:.2f}",
            va="center", ha="left", fontsize=10, fontweight="bold", color="#1F2937"
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_df["model_name"], fontsize=11, fontweight="medium")
    ax.invert_yaxis()  # Highest performing (lowest error) at top

    metric_name = metric.upper()
    ax.set_xlabel(f"{metric_name} ({'USD' if metric.lower() in ('mae', 'rmse') else ''}) — Lower is Better", fontsize=12)
    ax.set_title(
        title or f"NVDA Multi-Step Forecasting Benchmark Comparison | Metric: {metric_name}",
        fontsize=14, fontweight="bold", pad=12
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved model comparison bar chart to %s", relpath_str(out_p))
    return out_p


def plot_residual_distribution(
    residual_series_dict: Dict[str, np.ndarray],
    output_path: Union[str, Path],
    title: str = "NVDA Forecast Residual Error Distribution (USD)",
) -> Path:
    """Plot residual error boxplots and distributions across comparative models (full-width horizontal)."""
    out_p = Path(output_path)
    ensure_dir(out_p.parent)

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

    model_names = list(residual_series_dict.keys())
    data = [residual_series_dict[m].flatten() for m in model_names]

    box = ax.boxplot(
        data,
        tick_labels=model_names,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "yellow", "markeredgecolor": "black", "markersize": 6},
        medianprops={"color": "black", "linewidth": 1.5},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
    )

    colors = ["#93C5FD", "#FDE68A", "#FCA5A5", "#FECACA", "#A7F3D0", "#D1FAE5", "#DDD6FE", "#EDE9FE", "#CBD5E1"]
    for patch, c in zip(box["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("#374151")

    ax.axhline(0, color="#EF4444", linestyle="--", linewidth=1.5, alpha=0.8, label="Zero Error Baseline")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Residual Error e = (y_actual - y_pred) in USD", fontsize=12)
    ax.set_xticklabels(model_names, rotation=15, ha="right", fontsize=10.5, fontweight="medium")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=10, loc="lower right")

    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved residual distribution plot to %s", relpath_str(out_p))
    return out_p


def plot_test_actual_vs_predicted_series(
    dates: Sequence[str],
    actual_series: Sequence[float],
    predicted_dict: Dict[str, Sequence[float]],
    output_path: Union[str, Path],
    title: str = "NVDA Test Period Evaluation — Actual vs Predicted Prices (USD)",
    step_label: str = "Step 1 (Next Day Close)",
) -> Path:
    """Plot continuous actual vs predicted curves across the entire Test timeline (full-width horizontal)."""
    out_p = Path(output_path)
    ensure_dir(out_p.parent)

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

    # Format dates
    x_indices = np.arange(len(dates))
    ax.plot(x_indices, actual_series, label="Actual NVDA Close (USD)", color="#111827", linewidth=2.5, zorder=4)

    colors = {
        "ARIMA(5,1,0)": "#2563EB",
        "LinearRegression": "#D97706",
        "BiLSTM_Recursive": "#7C3AED",
        "LSTM_Recursive": "#DC2626",
        "CNN_Recursive": "#059669",
        "BiLSTM_Direct": "#A78BFA",
        "LSTM_Direct": "#F87171",
        "CNN_Direct": "#34D399",
    }

    for name, preds in predicted_dict.items():
        family, _, target = name.partition("_")
        if target in ("LogReturn_MSE", "LogReturn_HUBER"):
            c = colors.get(f"{family}_Recursive", "#6B7280")
            ls = "-" if target == "LogReturn_MSE" else "--"
        elif target in ("Close", "DeltaClose"):
            c = colors.get(f"{family}_Recursive", "#6B7280")
            ls = "-" if target == "Close" else "--"
        else:
            c = colors.get(name, "#6B7280")
            ls = "-" if "Recursive" in name or name in ("ARIMA(5,1,0)", "LinearRegression") else "--"
        lw = 1.8 if "BiLSTM" in name or "ARIMA" in name else 1.2
        ax.plot(x_indices, preds, label=name, color=c, linestyle=ls, linewidth=lw, alpha=0.9)

    ax.set_title(f"{title} | {step_label}", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Trading Session Date", fontsize=12)
    ax.set_ylabel("Stock Price (USD)", fontsize=12)

    # Clean tick dates (show ~10-12 dates across the axis)
    step_tick = max(1, len(dates) // 10)
    tick_pos = x_indices[::step_tick]
    tick_labels = [dates[i] for i in tick_pos]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, rotation=25, ha="right", fontsize=9.5)

    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5, loc="upper left", bbox_to_anchor=(1.01, 1))

    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved continuous actual vs predicted series plot to %s", relpath_str(out_p))
    return out_p

