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


def test_plotly_candlestick_and_forecast_builders():
    import plotly.graph_objects as go

    dates = pd.date_range("2026-01-05", periods=40, freq="B")
    rng = np.random.default_rng(123)
    closes = 62000.0 + np.cumsum(rng.normal(0, 300, size=len(dates)))
    opens = closes - rng.normal(0, 150, size=len(dates))
    highs = np.maximum(opens, closes) + np.abs(rng.normal(120, 60, size=len(dates)))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(120, 60, size=len(dates)))
    vols = rng.integers(150000, 900000, size=len(dates))
    df_mock = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=dates,
    )

    future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=5, freq="B")
    preds_map = {"LSTM": closes[-1] + np.array([100.0, 180.0, 220.0, 250.0, 290.0])}
    colors = {"LSTM": "#d97706"}

    fig_fc = stock_app.build_forecast_ohlc_figure(
        hist_df=df_mock.iloc[:-5],
        win_start_dt=dates[-10],
        origin_dt=dates[-6],
        future_dates=future_dates,
        preds_map=preds_map,
        model_names=["LSTM"],
        model_colors=colors,
        chart_mode="Nến Nhật (OHLC + Volume)",
        title="Test Candlestick Forecast",
        ma20_series=df_mock["Close"].rolling(20).mean().iloc[:-5],
        actual_future_df=df_mock.iloc[-5:],
        hose_bounds=(closes[-6] * 1.07, closes[-6] * 0.93),
    )
    assert isinstance(fig_fc, go.Figure)
    assert any(trace.type == "candlestick" for trace in fig_fc.data)

    fig_full = stock_app.build_full_candlestick_figure(df_mock, show_ma20=True, show_ma50=False)
    assert isinstance(fig_full, go.Figure)
    assert any(trace.type == "candlestick" for trace in fig_full.data)
    assert fig_full.layout.xaxis.rangeslider.visible is True


def test_live_ctr_data_loader_returns_valid_dataframe():
    df_snap = stock_app.load_ctr_data()
    df_live, src_label, _ = stock_app.load_live_ctr_data()
    assert len(df_live) >= len(df_snap)
    assert isinstance(src_label, str) and len(src_label) > 0
    assert df_live.index.is_monotonic_increasing
    # Any live appended rows strictly newer than snapshot must have valid positive Close & Volume
    newer = df_live[df_live.index > df_snap.index[-1]]
    if len(newer) > 0:
        assert (newer["Close"] > 0).all()
        assert (newer["Volume"] > 0).all()


def test_recursive_rollout_helpers_and_bundle():
    reg_path = Path("outputs/published/models/registry.json")
    registry = json.loads(reg_path.read_text(encoding="utf-8"))

    k_rec, note_rec = stock_app.resolve_bundle_key("Rolling Window CV (Branch rolling) - TH2 Warm", 5, recursive=True)
    assert k_rec == "rolling_th2_h1" and note_rec is None

    rng = np.random.default_rng(99)
    ctx = 60500.0 + np.cumsum(rng.normal(0, 300, size=120))
    win_5 = ctx[-5:]
    models = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]

    preds_rec, prof_rec = stock_app.predict_from_bundle_profiled(
        registry, k_rec, models, win_5, ctx, horizon=7, recursive=True
    )
    assert set(preds_rec.keys()) == set(models)
    assert len(prof_rec) == len(models)
    for mname, arr in preds_rec.items():
        assert arr.shape == (7,)
        assert np.all(np.isfinite(arr)) and np.all(arr > 0)

    cmp_csv = Path("outputs/published/multistep_direct_vs_recursive.csv")
    assert cmp_csv.exists(), "Direct vs Recursive comparison CSV must exist"
    df_cmp = pd.read_csv(cmp_csv)
    assert len(df_cmp) == 14
    assert set(df_cmp["Horizon"].unique()) == {"H=5", "H=7"}


def test_reconcile_live_daily_bars_recovers_lagged_trading_day_and_filters_holiday():
    daily_idx = pd.to_datetime(
        ["2026-11-24 00:00:00+07:00", "2026-11-25 00:00:00+07:00", "2026-11-26 00:00:00+07:00", "2026-11-27 00:00:00+07:00"]
    )
    daily_df = pd.DataFrame(
        {
            "Open": [60500.0, 60700.0, 57500.0, 56900.0],
            "High": [60500.0, 60800.0, 58400.0, 56900.0],
            "Low": [60500.0, 58600.0, 56900.0, 56900.0],
            "Close": [60500.0, 58600.0, 56900.0, 56900.0],
            "Volume": [0, 208700, 262400, 0],
        },
        index=daily_idx,
    )

    # 2026-11-24 is a real holiday (no intraday rows).
    # 2026-11-25 already has valid 1d bar (must win over 1h volume sum).
    # 2026-11-27 has lagged 1d Volume=0, but real intraday trading including a 0-volume bar.
    intraday_idx = pd.to_datetime(
        [
            "2026-11-25 09:00:00+07:00",
            "2026-11-25 14:00:00+07:00",
            "2026-11-27 09:00:00+07:00",
            "2026-11-27 10:00:00+07:00",
            "2026-11-27 14:00:00+07:00",
        ]
    )
    intraday_df = pd.DataFrame(
        {
            "Open": [60700.0, 59100.0, 56800.0, 57700.0, 57200.0],
            "High": [60800.0, 59200.0, 58000.0, 57900.0, 58600.0],
            "Low": [59700.0, 58600.0, 56800.0, 57300.0, 57000.0],
            "Close": [59700.0, 58600.0, 57700.0, 57300.0, 58600.0],
            "Volume": [0, 88588, 55400, 0, 81091],
        },
        index=intraday_idx,
    )

    reconciled, recovered = stock_app.reconcile_live_daily_bars(daily_df, intraday_df)
    assert list(reconciled.index) == [
        pd.Timestamp("2026-11-25"),
        pd.Timestamp("2026-11-26"),
        pd.Timestamp("2026-11-27"),
    ]
    assert recovered == [pd.Timestamp("2026-11-27")]
    # Official 1d volume preserved on 2026-11-25
    assert reconciled.loc[pd.Timestamp("2026-11-25"), "Volume"] == 208700
    # Lagged 2026-11-27 recovered cleanly from 1h bars
    row_27 = reconciled.loc[pd.Timestamp("2026-11-27")]
    assert row_27["Open"] == 56800.0
    assert row_27["High"] == 58600.0
    assert row_27["Low"] == 56800.0
    assert row_27["Close"] == 58600.0
    assert row_27["Volume"] == 136491
    # Holiday 2026-11-24 stays filtered out
    assert pd.Timestamp("2026-11-24") not in reconciled.index
