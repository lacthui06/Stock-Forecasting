"""Tests for StockVision Streamlit inference helpers and checkpoint compatibility (CTR.VN, L=5)."""

import json
from pathlib import Path
import numpy as np
import pytest

import pandas as pd

from src.models.baselines import LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.datasets.features import build_quantitative_features
import app as stock_app


def test_resolve_bundle_keys():
    k1, n1 = stock_app.resolve_bundle_key("Single-Split Chronological (70/15/15)", 5)
    assert k1 == "single_split_h5" and n1 is None

    k2, n2 = stock_app.resolve_bundle_key("Expanding Window CV (Branch main) - TH2 Warm", 1)
    assert k2 == "expanding_th2_h1" and n2 is None

    k3, n3 = stock_app.resolve_bundle_key("Rolling Window CV (Branch rolling) - TH2 Warm", 7)
    assert k3 == "rolling_th1_h7" and n3 is not None


def test_published_checkpoints_inference_ctr_l5():
    reg_path = Path("outputs/published/models/registry.json")
    assert reg_path.exists(), "Published CTR.VN model registry must exist"
    registry = json.loads(reg_path.read_text(encoding="utf-8"))

    # Mock causal context (120 sessions around CTR.VN typical level ~60,000 VND)
    rng = np.random.default_rng(42)
    ctx = 60000.0 + np.cumsum(rng.normal(0, 400, size=120))
    win_5 = ctx[-5:]
    models = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]

    for horizon in (1, 5, 7):
        key = f"single_split_h{horizon}"
        preds = stock_app.predict_from_bundle(registry, key, models, win_5, ctx, horizon=horizon)
        assert set(preds.keys()) == set(models)
        for mname, arr in preds.items():
            assert arr.shape == (horizon,), f"{mname} H={horizon} shape mismatch"
            assert np.all(np.isfinite(arr)), f"{mname} H={horizon} non-finite"
            assert np.all(arr > 0), f"{mname} H={horizon} non-positive VND price"


def test_published_checkpoints_profiled_and_benchmark_csv():
    reg_path = Path("outputs/published/models/registry.json")
    registry = json.loads(reg_path.read_text(encoding="utf-8"))

    rng = np.random.default_rng(7)
    ctx = 61000.0 + np.cumsum(rng.normal(0, 350, size=120))
    win_5 = ctx[-5:]
    models = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]

    preds, profiles = stock_app.predict_from_bundle_profiled(registry, "single_split_h5", models, win_5, ctx, horizon=5)
    assert set(preds.keys()) == set(models)
    assert len(profiles) == len(models)
    for prof in profiles:
        assert prof["Thời Gian 1 Lần Dự Báo (ms)"] > 0
        assert prof["Số Tham Số"] > 0
        assert prof["Dung Lượng File Checkpoint (KB)"] > 0

    bench_csv = Path("outputs/published/model_benchmark_resources.csv")
    bench_env = Path("outputs/published/benchmark_environment.json")
    assert bench_csv.exists(), "Published resource benchmark CSV must exist"
    assert bench_env.exists(), "Published benchmark environment JSON must exist"
    df_bench = pd.read_csv(bench_csv)
    assert len(df_bench) == 12
    assert set(df_bench["Mô Hình"].unique()) == set(models)
    assert set(df_bench["Horizon"].unique()) == {"H=1", "H=5", "H=7"}
