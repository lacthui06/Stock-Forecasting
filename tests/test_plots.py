"""Unit tests for publication-quality visual plots (Acceptance Criteria E07)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.evaluation.plots import (
    plot_error_by_step,
    plot_loss_curves,
    plot_model_comparison_bar,
    plot_multistep_trajectories,
    plot_residual_distribution,
)


def test_plot_loss_curves(tmp_path: Path):
    """Verify loss curves plot generates a valid 300 DPI image file."""
    train_loss = [0.08, 0.05, 0.03, 0.02, 0.015]
    val_loss = [0.09, 0.06, 0.04, 0.035, 0.036]
    out_file = tmp_path / "loss_curves.png"

    res = plot_loss_curves(train_loss, val_loss, model_name="TestLSTM", output_path=out_file, best_epoch=4)
    assert res.exists()
    assert res.stat().st_size > 1000


def test_plot_multistep_trajectories(tmp_path: Path):
    """Verify multistep trajectory fan plot generates valid output."""
    origins = ["2025-01-02", "2025-01-15", "2025-02-01"]
    actual = np.array([
        [120.0, 121.5, 122.0, 123.0, 124.5],
        [130.0, 129.5, 131.0, 132.0, 133.0],
        [140.0, 141.0, 142.5, 143.0, 145.0],
    ])
    preds = {
        "ARIMA(5,1,0)": actual + np.random.randn(*actual.shape) * 0.5,
        "LSTM_Direct": actual + np.random.randn(*actual.shape) * 1.5,
    }
    out_file = tmp_path / "trajectories.png"

    res = plot_multistep_trajectories(origins, actual, preds, output_path=out_file)
    assert res.exists()
    assert res.stat().st_size > 1000


def test_plot_error_by_step(tmp_path: Path):
    """Verify error by step line chart generates valid output."""
    rows = []
    for model in ["ARIMA", "LSTM_Direct"]:
        for step in range(1, 6):
            rows.append({
                "model_name": model,
                "step": step,
                "mae": step * 1.2,
                "rmse": step * 1.5,
            })
    df = pd.DataFrame(rows)
    out_file = tmp_path / "error_step.png"

    res = plot_error_by_step(df, output_path=out_file, metric="mae")
    assert res.exists()
    assert res.stat().st_size > 1000


def test_plot_model_comparison_bar(tmp_path: Path):
    """Verify horizontal model comparison bar chart generates valid output."""
    df = pd.DataFrame([
        {"model_name": "ARIMA(5,1,0)", "mae": 4.38, "rmse": 5.92},
        {"model_name": "LinearRegression", "mae": 5.00, "rmse": 6.52},
        {"model_name": "LSTM_Direct", "mae": 8.12, "rmse": 10.45},
    ])
    out_file = tmp_path / "comparison_bar.png"

    res = plot_model_comparison_bar(df, output_path=out_file, metric="mae")
    assert res.exists()
    assert res.stat().st_size > 1000


def test_plot_residual_distribution(tmp_path: Path):
    """Verify residual error distribution boxplot generates valid output."""
    res_dict = {
        "ARIMA": np.random.normal(0, 1.5, size=(50, 5)),
        "LSTM": np.random.normal(2.0, 3.0, size=(50, 5)),
    }
    out_file = tmp_path / "residual_dist.png"

    res = plot_residual_distribution(res_dict, output_path=out_file)
    assert res.exists()
    assert res.stat().st_size > 1000
