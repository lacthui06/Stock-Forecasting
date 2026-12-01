"""
StockVision — Ứng dụng Web Tương Tác Dự Báo Giá Cổ Phiếu CTR.VN (Viettel Construction - Sàn HOSE)
Cấu hình chuẩn: Lookback L = 5 phiên | Chân trời H trong {1, 5, 7} | 4 mô hình cốt lõi | 4 đặc trưng I(0) rút gọn.
Sử dụng trực tiếp các model checkpoints đã huấn luyện tại outputs/published/models/.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
from pandas.tseries.offsets import BDay
from statsmodels.tsa.arima.model import ARIMAResults
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.features import build_quantitative_features
from src.evaluation.metrics import calculate_metrics
from src.models.baselines import LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.predict.forecaster import rollout_linear_recursive, rollout_torch_logreturn_recursive

TICKER = "CTR.VN"
LOOKBACK = 5
CSV_PATH = ROOT_DIR / "data" / "raw" / f"{TICKER}.csv"
REGISTRY_PATH = ROOT_DIR / "outputs" / "published" / "models" / "registry.json"
PUB_DIR = ROOT_DIR / "outputs" / "published"

st.set_page_config(
    page_title="StockVision · CTR.VN Forecasting (L=5)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.85rem;
        font-weight: 800;
        color: inherit;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 0.98rem;
        color: inherit;
        opacity: 0.78;
        margin-bottom: 1.0rem;
    }
    .info-box {
        background-color: rgba(37, 99, 235, 0.12);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-left: 4px solid #3b82f6;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.92rem;
        color: inherit;
    }
    .warn-box {
        background-color: rgba(217, 119, 6, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.38);
        border-left: 4px solid #f59e0b;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-top: 0.75rem;
        font-size: 0.88rem;
        color: inherit;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


REQ_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _to_vn_naive_index(index: Any) -> pd.DatetimeIndex:
    """Convert DatetimeIndex-like object to timezone-naive Asia/Ho_Chi_Minh timestamps."""
    idx = pd.to_datetime(index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Ho_Chi_Minh").tz_localize(None)
    return idx


def _normalize_price_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.index = _to_vn_naive_index(out.index).normalize()
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(subset=REQ_OHLCV_COLS)


def aggregate_intraday_to_daily(intraday_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Aggregate intraday OHLCV bars (e.g. 1h) into daily sessions filtered by positive Close and Volume."""
    if intraday_df is None or intraday_df.empty:
        return pd.DataFrame(columns=REQ_OHLCV_COLS)

    work = intraday_df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        work.columns = work.columns.get_level_values(0)
    if any(col not in work.columns for col in REQ_OHLCV_COLS):
        return pd.DataFrame(columns=REQ_OHLCV_COLS)

    work = work[REQ_OHLCV_COLS].dropna(subset=REQ_OHLCV_COLS).copy()
    if work.empty:
        return pd.DataFrame(columns=REQ_OHLCV_COLS)

    work.index = _to_vn_naive_index(work.index)
    work = work.sort_index()
    work = work[work["Close"] > 0]
    if work.empty:
        return pd.DataFrame(columns=REQ_OHLCV_COLS)

    daily = work.groupby(work.index.normalize()).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    daily.index.name = "Date"
    return daily[(daily["Close"] > 0) & (daily["Volume"] > 0)].sort_index()


def reconcile_live_daily_bars(
    daily_df: Optional[pd.DataFrame],
    intraday_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[pd.Timestamp]]:
    """Keep valid daily bars (Volume > 0) and recover lagged/missing trading days from intraday data."""
    if daily_df is None or daily_df.empty:
        valid_daily = pd.DataFrame(columns=REQ_OHLCV_COLS)
    else:
        norm_daily = _normalize_price_df(daily_df)
        valid_daily = norm_daily[(norm_daily["Close"] > 0) & (norm_daily["Volume"] > 0)].copy()

    intraday_daily = aggregate_intraday_to_daily(intraday_df)
    if intraday_daily.empty:
        return valid_daily, []

    extra_days = intraday_daily.loc[~intraday_daily.index.isin(valid_daily.index), REQ_OHLCV_COLS]
    if extra_days.empty:
        return valid_daily, []

    recovered_dates = list(extra_days.index)
    if valid_daily.empty:
        combined = extra_days.sort_index()
    else:
        # Align columns when appending synthesized daily OHLCV rows onto full daily frame
        aligned_extra = extra_days.reindex(columns=valid_daily.columns)
        combined = pd.concat([valid_daily, aligned_extra]).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
    return combined, recovered_dates


@st.cache_data(show_spinner=False)
def load_ctr_data() -> pd.DataFrame:
    """Load frozen benchmark CSV snapshot (used for chronological 70/15/15 Holdout Backtest)."""
    if CSV_PATH.exists():
        raw = pd.read_csv(CSV_PATH, index_col=0)
        return _normalize_price_df(raw)
    hist = yf.Ticker(TICKER).history(period="5y", interval="1d", auto_adjust=False)
    return _normalize_price_df(hist)


@st.cache_data(ttl=900, show_spinner=False)
def load_live_ctr_data() -> Tuple[pd.DataFrame, str, Optional[str]]:
    """Fetch real-time CTR.VN sessions via Yahoo Finance API with 1h intraday fallback for lagged daily bars."""
    base_df = load_ctr_data()
    try:
        ticker_obj = yf.Ticker(TICKER)
        fresh_daily = ticker_obj.history(period="3mo", interval="1d", auto_adjust=False)
        if fresh_daily is not None and not fresh_daily.empty:
            daily_norm = _normalize_price_df(fresh_daily)
            valid_daily = daily_norm[(daily_norm["Close"] > 0) & (daily_norm["Volume"] > 0)]
            latest_vn_date = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize()
            needs_intraday_fallback = (
                valid_daily.empty
                or valid_daily.index[-1] < latest_vn_date
                or bool((daily_norm[daily_norm.index >= base_df.index[-1]]["Volume"] <= 0).any())
            )
            fresh_intraday = None
            if needs_intraday_fallback:
                try:
                    fresh_intraday = ticker_obj.history(period="1mo", interval="1h", auto_adjust=False)
                except Exception:
                    fresh_intraday = None

            fresh_clean, recovered_dates = reconcile_live_daily_bars(fresh_daily, fresh_intraday)
            if not fresh_clean.empty:
                recent_slice = fresh_clean[fresh_clean.index >= base_df.index[-1]]
                recovered_recent = [d for d in recovered_dates if d >= base_df.index[-1]]
                merged = pd.concat([base_df, recent_slice])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                if recovered_recent:
                    rec_str = ", ".join(d.strftime("%Y-%m-%d") for d in recovered_recent)
                    return merged, f"Yahoo Finance Live API ({TICKER} · bổ sung nến 1h: {rec_str})", None
                return merged, f"Yahoo Finance Live API ({TICKER})", None
        return base_df, "Offline Snapshot (API trả về rỗng)", "Yahoo Finance API hiện chưa trả về dữ liệu mới."
    except Exception as exc:
        return base_df, "Offline Snapshot (Mất kết nối API)", f"Không thể kết nối Yahoo Finance ({exc})."


@st.cache_data(show_spinner=False)
def load_registry() -> Dict:
    if not REGISTRY_PATH.exists():
        return {}
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_published_csv(filename: str) -> pd.DataFrame:
    p = PUB_DIR / filename
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_resource(show_spinner=False)
def load_linear_model(path_str: str) -> Tuple[LinearRegressionBaseline, float, float]:
    payload = json.loads((ROOT_DIR / path_str).read_text(encoding="utf-8"))
    mod = LinearRegressionBaseline(lookback=payload["lookback"], horizon=payload["horizon"])
    mod.model.coef_ = np.array(payload["coef"], dtype=np.float64)
    mod.model.intercept_ = np.array(payload["intercept"], dtype=np.float64)
    mod.is_fitted = True
    return mod, float(payload["tr_mean"]), float(payload["tr_std"])


@st.cache_resource(show_spinner=False)
def load_arima_results(path_str: str) -> ARIMAResults:
    return ARIMAResults.load(str(ROOT_DIR / path_str))


@st.cache_resource(show_spinner=False)
def load_torch_model(path_str: str, model_kind: str):
    ckpt = torch.load(ROOT_DIR / path_str, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    if model_kind == "LSTM":
        mod = LSTMForecaster(
            input_dim=arch["input_dim"],
            hidden_dim=arch["hidden_dim"],
            num_layers=arch["num_layers"],
            dropout=arch["dropout"],
            horizon=arch["horizon"],
        )
    else:
        mod = CNN1DForecaster(
            input_dim=arch["input_dim"],
            channels=arch["channels"],
            kernel_size=arch["kernel_size"],
            dropout=arch["dropout"],
            horizon=arch["horizon"],
        )
    mod.load_state_dict(ckpt["model_state_dict"])
    mod.eval()
    return mod


def resolve_bundle_key(strategy_label: str, horizon: int, recursive: bool = False) -> Tuple[str, Optional[str]]:
    note = None
    target_h = 1 if (recursive and horizon > 1) else horizon
    if strategy_label == "Single-Split Chronological (70/15/15)":
        prefix = "single_split"
    elif strategy_label == "Expanding Window CV (Branch main) - TH1 Cold":
        prefix = "expanding_th1"
    elif strategy_label == "Expanding Window CV (Branch main) - TH2 Warm":
        if target_h == 1:
            prefix = "expanding_th2"
        else:
            prefix = "expanding_th1"
            note = f"TH2 Warm Start được đánh giá chuyên biệt cho H=1; với H={horizon} (Direct), hệ thống dùng Expanding Holdout (TH1). Bật 'Recursive Cuốn chiếu' để dùng trực tiếp trọng số TH2 H=1."
    elif strategy_label == "Rolling Window CV (Branch rolling) - TH1 Cold":
        prefix = "rolling_th1"
    else:
        if target_h == 1:
            prefix = "rolling_th2"
        else:
            prefix = "rolling_th1"
            note = f"TH2 Warm Start được đánh giá chuyên biệt cho H=1; với H={horizon} (Direct), hệ thống dùng Rolling Holdout (TH1). Bật 'Recursive Cuốn chiếu' để dùng trực tiếp trọng số TH2 H=1."
    return f"{prefix}_h{target_h}", note


@st.cache_data(show_spinner=False)
def load_benchmark_env() -> Dict[str, Any]:
    p = PUB_DIR / "benchmark_environment.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def predict_from_bundle_profiled(
    registry: Dict,
    bundle_key: str,
    model_names: List[str],
    window_5: np.ndarray,
    causal_context_prices: np.ndarray,
    horizon: int,
    recursive: bool = False,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Run genuine model inference (Direct or Recursive rollout) and profile latency + footprint."""
    if bundle_key not in registry:
        raise KeyError(f"Không tìm thấy checkpoint bundle '{bundle_key}' trong {REGISTRY_PATH}.")
    bundle = registry[bundle_key]
    win = np.asarray(window_5, dtype=np.float64).ravel()
    assert len(win) == LOOKBACK, f"Yeu cau dung {LOOKBACK} phien lookback, nhan {len(win)}."

    preds: Dict[str, np.ndarray] = {}
    profiles: List[Dict[str, Any]] = []
    win_ret = np.log(win[1:] / win[:-1])[np.newaxis, :, np.newaxis]
    last_close = float(win[-1])
    ctx = np.asarray(causal_context_prices, dtype=np.float64).ravel()
    if len(ctx) < 30:
        ctx = win
    use_rec = bool(recursive and horizon > 1)

    for mname in model_names:
        art = bundle[mname]
        art_path = ROOT_DIR / art["path"]
        disk_kb = os.path.getsize(art_path) / 1024.0 if art_path.exists() else 0.0

        if mname == "Linear Regression":
            lr_mod, tr_m, tr_s = load_linear_model(art["path"])
            t0 = time.perf_counter_ns()
            if use_rec:
                p_arr = rollout_linear_recursive(lr_mod, win, tr_m, tr_s, steps=horizon).ravel()
            else:
                x_scaled = (win.reshape(1, -1) - tr_m) / tr_s
                p_arr = (lr_mod.predict(x_scaled) * tr_s + tr_m).ravel()[:horizon].astype(np.float64)
            lat_ms = (time.perf_counter_ns() - t0) / 1e6
            preds[mname] = p_arr
            n_params = int(lr_mod.count_parameters())
            w_kb = (lr_mod.model.coef_.nbytes + lr_mod.model.intercept_.nbytes) / 1024.0
            mode_note = f"Recursive x{horizon} (4 cũ + 1 mới)" if use_rec else "Direct OLS"
        elif mname == "ARIMA(5,1,0)":
            ar_res = load_arima_results(art["path"])
            t0 = time.perf_counter_ns()
            applied = ar_res.apply(ctx[-120:], refit=False)
            fc = np.asarray(applied.forecast(steps=horizon), dtype=np.float64).ravel()
            lat_ms = (time.perf_counter_ns() - t0) / 1e6
            preds[mname] = fc[:horizon]
            n_params = int(len(ar_res.params))
            w_kb = float(ar_res.params.nbytes) / 1024.0
            mode_note = "Recursive tự nhiên (Kalman/AR)"
        elif mname in ("LSTM", "1D-CNN"):
            t_mod = load_torch_model(art["path"], mname)
            t0 = time.perf_counter_ns()
            if use_rec:
                p_price = rollout_torch_logreturn_recursive(t_mod, win, steps=horizon).ravel()
            else:
                with torch.no_grad():
                    p_ret = t_mod(torch.tensor(win_ret, dtype=torch.float32)).numpy().ravel()[:horizon]
                    p_price = last_close * np.exp(p_ret)
            lat_ms = (time.perf_counter_ns() - t0) / 1e6
            preds[mname] = p_price
            n_params = int(t_mod.count_parameters())
            total_b = sum(p.numel() * p.element_size() for p in t_mod.parameters())
            total_b += sum(b.numel() * b.element_size() for b in t_mod.buffers())
            w_kb = total_b / 1024.0
            mode_note = f"Recursive x{horizon} (4 cũ + 1 mới)" if use_rec else f"Direct H={horizon}"
        else:
            continue

        profiles.append({
            "Mô Hình": mname,
            "Cơ Chế Suy Luận": mode_note,
            "Thời Gian 1 Lần Dự Báo (ms)": round(lat_ms, 4),
            "Số Tham Số": n_params,
            "Bộ Nhớ Trọng Số (KB)": round(w_kb, 3),
            "Dung Lượng File Checkpoint (KB)": round(disk_kb, 2),
        })

    return preds, profiles


def predict_from_bundle(
    registry: Dict,
    bundle_key: str,
    model_names: List[str],
    window_5: np.ndarray,
    causal_context_prices: np.ndarray,
    horizon: int,
    recursive: bool = False,
) -> Dict[str, np.ndarray]:
    """Run genuine model inference using saved weights on a 5-day window (plus causal context for ARIMA)."""
    preds, _ = predict_from_bundle_profiled(
        registry=registry,
        bundle_key=bundle_key,
        model_names=model_names,
        window_5=window_5,
        causal_context_prices=causal_context_prices,
        horizon=horizon,
        recursive=recursive,
    )
    return preds


def _date_strs(idx: pd.DatetimeIndex) -> List[str]:
    return [d.strftime("%Y-%m-%d") for d in idx]


def _style_stock_subplots(fig: go.Figure, title: str, height: int = 580, show_rangeslider: bool = False) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=15)),
        height=height,
        hovermode="x unified",
        margin=dict(l=55, r=25, t=95, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(148,163,184,0.35)",
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis_rangeslider_visible=show_rangeslider,
        xaxis2_rangeslider_visible=False,
    )
    fig.update_xaxes(
        rangebreaks=[dict(bounds=["sat", "mon"])],
        showgrid=True,
        gridcolor="rgba(148,163,184,0.22)",
    )
    fig.update_yaxes(title_text="Giá (VND)", tickformat=",.0f", row=1, col=1, showgrid=True, gridcolor="rgba(148,163,184,0.22)")
    fig.update_yaxes(title_text="Khối lượng", tickformat=",.0f", row=2, col=1, showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig


def build_forecast_ohlc_figure(
    hist_df: pd.DataFrame,
    win_start_dt: pd.Timestamp,
    origin_dt: pd.Timestamp,
    future_dates: pd.DatetimeIndex,
    preds_map: Dict[str, np.ndarray],
    model_names: List[str],
    model_colors: Dict[str, str],
    chart_mode: str,
    title: str,
    ma20_series: Optional[pd.Series] = None,
    ma50_series: Optional[pd.Series] = None,
    actual_future_df: Optional[pd.DataFrame] = None,
    hose_bounds: Optional[Tuple[float, float]] = None,
    show_rangeslider: bool = False,
) -> go.Figure:
    """Create interactive Plotly candlestick/line chart with Volume and multi-model forecast overlay."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.76, 0.24],
    )

    hist_x = _date_strs(hist_df.index)
    is_candle = chart_mode.startswith("Nến")

    if is_candle:
        fig.add_trace(
            go.Candlestick(
                x=hist_x,
                open=hist_df["Open"],
                high=hist_df["High"],
                low=hist_df["Low"],
                close=hist_df["Close"],
                name="Nến Nhật CTR.VN (OHLC)",
                increasing_line_color="#16a34a",
                increasing_fillcolor="#22c55e",
                decreasing_line_color="#dc2626",
                decreasing_fillcolor="#ef4444",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=hist_x,
                y=hist_df["Close"],
                mode="lines+markers",
                name="Giá đóng cửa CTR.VN",
                line=dict(color="#38bdf8", width=2.3),
                marker=dict(size=5),
            ),
            row=1,
            col=1,
        )

    if ma20_series is not None and not ma20_series.dropna().empty:
        fig.add_trace(
            go.Scatter(
                x=hist_x,
                y=ma20_series.values,
                mode="lines",
                name="MA20",
                line=dict(color="#6366f1", width=1.6, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if ma50_series is not None and not ma50_series.dropna().empty:
        fig.add_trace(
            go.Scatter(
                x=hist_x,
                y=ma50_series.values,
                mode="lines",
                name="MA50",
                line=dict(color="#ec4899", width=1.6, dash="dashdot"),
            ),
            row=1,
            col=1,
        )

    # Volume bars colored by candle direction
    vol_colors = [
        "rgba(22,163,74,0.70)" if float(c) >= float(o) else "rgba(220,38,38,0.70)"
        for o, c in zip(hist_df["Open"], hist_df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=hist_x,
            y=hist_df["Volume"],
            name="Khối lượng (CP)",
            marker_color=vol_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Anchor dates from origin (t) to t+H
    origin_str = origin_dt.strftime("%Y-%m-%d")
    win_start_str = win_start_dt.strftime("%Y-%m-%d")
    anchor_x = [origin_str] + _date_strs(future_dates)
    origin_close = float(hist_df["Close"].iloc[-1])

    if actual_future_df is not None and len(actual_future_df) > 0:
        if is_candle:
            fut_x = _date_strs(actual_future_df.index)
            fig.add_trace(
                go.Candlestick(
                    x=fut_x,
                    open=actual_future_df["Open"],
                    high=actual_future_df["High"],
                    low=actual_future_df["Low"],
                    close=actual_future_df["Close"],
                    name="Nến Thực Tế (Out-of-Sample)",
                    increasing_line_color="#0f766e",
                    increasing_fillcolor="rgba(13,148,136,0.45)",
                    decreasing_line_color="#9f1239",
                    decreasing_fillcolor="rgba(190,18,60,0.45)",
                ),
                row=1,
                col=1,
            )
            fut_vol_colors = [
                "rgba(13,148,136,0.45)" if float(c) >= float(o) else "rgba(190,18,60,0.45)"
                for o, c in zip(actual_future_df["Open"], actual_future_df["Close"])
            ]
            fig.add_trace(
                go.Bar(
                    x=fut_x,
                    y=actual_future_df["Volume"],
                    name="KL Thực tế",
                    marker_color=fut_vol_colors,
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=anchor_x,
                y=np.concatenate([[origin_close], actual_future_df["Close"].values]),
                mode="lines+markers",
                name="Đường Giá Thực Tế (Actual Close)",
                line=dict(color="#a855f7", width=2.6),
                marker=dict(symbol="diamond", size=7, color="#a855f7"),
            ),
            row=1,
            col=1,
        )

    for mname in model_names:
        y_pred = np.concatenate([[origin_close], preds_map[mname]])
        fig.add_trace(
            go.Scatter(
                x=anchor_x,
                y=y_pred,
                mode="lines+markers",
                name=f"Dự báo {mname}",
                line=dict(color=model_colors[mname], width=2.2, dash="dash"),
                marker=dict(size=7),
            ),
            row=1,
            col=1,
        )

    # Highlight L=5 lookback window and Origin line using pure add_shape (Pandas 3 safe)
    fig.add_shape(
        type="rect",
        x0=win_start_str,
        x1=origin_str,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        fillcolor="rgba(37, 99, 235, 0.10)",
        line=dict(width=0),
        layer="below",
    )
    fig.add_shape(
        type="line",
        x0=origin_str,
        x1=origin_str,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(color="#dc2626", width=1.6, dash="dot"),
    )
    fig.add_annotation(
        x=origin_str,
        y=0.98,
        xref="x",
        yref="paper",
        text=f"Origin ({origin_str}) · L=5",
        showarrow=False,
        xanchor="right",
        font=dict(size=10.5, color="#ffffff"),
        bgcolor="rgba(220,38,38,0.88)",
    )

    if hose_bounds is not None:
        upper, lower = hose_bounds
        fig.add_hline(
            y=upper,
            line_dash="dot",
            line_color="rgba(220,38,38,0.65)",
            annotation_text=f"Trần +7% t+1 ({upper:,.0f} đ)",
            annotation_position="top left",
            row=1,
            col=1,
        )
        fig.add_hline(
            y=lower,
            line_dash="dot",
            line_color="rgba(22,163,74,0.65)",
            annotation_text=f"Sàn -7% t+1 ({lower:,.0f} đ)",
            annotation_position="bottom left",
            row=1,
            col=1,
        )

    return _style_stock_subplots(
        fig,
        title=title,
        height=610 if show_rangeslider else 590,
        show_rangeslider=show_rangeslider,
    )


def build_full_candlestick_figure(df: pd.DataFrame, show_ma20: bool = True, show_ma50: bool = True) -> go.Figure:
    """Create full 5-year interactive Japanese Candlestick + Volume explorer with Rangeslider."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.74, 0.26],
    )
    x_dates = _date_strs(df.index)
    fig.add_trace(
        go.Candlestick(
            x=x_dates,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Nến Nhật CTR.VN (OHLC)",
            increasing_line_color="#16a34a",
            increasing_fillcolor="#22c55e",
            decreasing_line_color="#dc2626",
            decreasing_fillcolor="#ef4444",
        ),
        row=1,
        col=1,
    )
    if show_ma20:
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=df["Close"].rolling(20).mean(),
                mode="lines",
                name="MA20",
                line=dict(color="#2563eb", width=1.6),
            ),
            row=1,
            col=1,
        )
    if show_ma50:
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=df["Close"].rolling(50).mean(),
                mode="lines",
                name="MA50",
                line=dict(color="#d97706", width=1.6),
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "rgba(22,163,74,0.70)" if float(c) >= float(o) else "rgba(220,38,38,0.70)"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=x_dates,
            y=df["Volume"],
            name="Khối lượng (CP)",
            marker_color=vol_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig = _style_stock_subplots(
        fig,
        title=f"CTR.VN — Biểu Đồ Nến Nhật Toàn Cảnh ({len(df)} Phiên: {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d})",
        height=640,
        show_rangeslider=True,
    )
    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all", label="Tất cả"),
            ]
        ),
        rangeslider=dict(visible=True, thickness=0.06),
        row=1,
        col=1,
    )
    fig.update_layout(margin=dict(l=55, r=25, t=115, b=40))
    return fig


def main() -> None:
    df = load_ctr_data()
    df_live, live_source_label, live_err = load_live_ctr_data()
    registry = load_registry()

    if not registry:
        st.error("Chưa có checkpoint trong outputs/published/models/registry.json. Vui lòng chạy script huấn luyện trước.")
        st.stop()

    st.markdown('<div class="main-header">StockVision — Hệ Thống Dự Báo Giá Cổ Phiếu Viettel Construction (CTR.VN)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Sàn HOSE (Đơn vị: VND, ±7%/phiên) · Lookback cố định L = 5 phiên (1 tuần giao dịch) · 4 đặc trưng trực giao dừng I(0) · 4 mô hình đối đầu</div>',
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("Cấu Hình Mô Hình")
        st.text_input("Mã cổ phiếu", value="CTR.VN (HOSE · VND)", disabled=True)
        st.text_input("Lookback Window", value="L = 5 phiên (Cố định)", disabled=True)

        horizon = st.selectbox(
            "Chân trời dự báo (Horizon)",
            options=[1, 5, 7],
            index=1,
            format_func=lambda h: f"H = {h} ({'Đơn bước t+1' if h == 1 else ('1 tuần t+1..t+5' if h == 5 else '7 phiên t+1..t+7')})",
        )

        if horizon > 1:
            multistep_mode = st.radio(
                "Chiến lược dự báo đa bước",
                options=[
                    "Direct Multi-Output (Xuất thẳng H bước)",
                    "Recursive Cuốn chiếu (4 cũ + 1 mới lặp H lần)",
                ],
                index=0,
            )
            use_recursive = multistep_mode.startswith("Recursive")
        else:
            use_recursive = False

        strategy_options = [
            "Single-Split Chronological (70/15/15)",
            "Expanding Window CV (Branch main) - TH1 Cold",
            "Expanding Window CV (Branch main) - TH2 Warm",
            "Rolling Window CV (Branch rolling) - TH1 Cold",
            "Rolling Window CV (Branch rolling) - TH2 Warm",
        ]
        strategy_label = st.selectbox("Nhánh / Chiến lược đánh giá", options=strategy_options, index=0)

        all_models = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]
        selected_models = st.multiselect(
            "Chọn mô hình đối đầu",
            options=all_models,
            default=all_models,
        )
        if not selected_models:
            st.warning("Vui lòng chọn ít nhất 1 mô hình để suy luận.")
            st.stop()

        bundle_key, note_msg = resolve_bundle_key(strategy_label, horizon, recursive=use_recursive)
        if note_msg:
            st.info(note_msg)

        st.divider()
        st.subheader("Hiển Thị Biểu Đồ Tương Tác")
        chart_mode = st.radio(
            "Kiểu biểu đồ giá lịch sử",
            options=["Nến Nhật (OHLC + Volume)", "Đường giá (Close)"],
            index=0,
        )
        show_ma20 = st.checkbox("Hiển thị đường trung bình MA20", value=True)
        show_ma50 = st.checkbox("Hiển thị đường trung bình MA50", value=False)

        st.divider()
        st.subheader("Thông Số Snapshot CTR.VN")
        n_total = len(df)
        n_tr = int(n_total * 0.70)
        n_va = int(n_total * 0.15)
        n_dev = n_tr + n_va
        n_te = n_total - n_dev
        st.markdown(
            f"- **Snapshot Benchmark (`CTR.VN.csv`):** `{n_total}` phiên (`{df.index[0]:%Y-%m-%d}` -> `{df.index[-1]:%Y-%m-%d}`)\n"
            f"- **Phân chia 70/15/15:** `{n_tr}` / `{n_va}` / `{n_te}`\n"
            f"- **Live API (`{live_source_label}`):** `{len(df_live)}` phiên tới `{df_live.index[-1]:%Y-%m-%d}`\n"
            f"- **4 đặc trưng rút gọn I(0):**\n"
            f"  1. `log_return`\n"
            f"  2. `intraday_spread`\n"
            f"  3. `volume_ratio`\n"
            f"  4. `trend_dist_ma20`"
        )

    tab_live, tab_bt, tab_bench = st.tabs([
        "1. Dự Báo Thực Tế & Nến Nhật (Live CTR.VN)",
        "2. Kiểm Định Lịch Sử (Backtest Holdout Test)",
        "3. Bảng Hiệu Năng, Tài Nguyên & EDA",
    ])

    model_colors = {
        "Linear Regression": "#2563eb",
        "ARIMA(5,1,0)": "#16a34a",
        "LSTM": "#d97706",
        "1D-CNN": "#dc2626",
    }
    mode_tag = f"Recursive H=1x{horizon}" if (use_recursive and horizon > 1) else f"Direct H={horizon}"

    # ==========================================================
    # TAB 1: DỰ BÁO THỰC TẾ & NẾN NHẬT TOÀN CẢNH (LIVE CTR.VN)
    # ==========================================================
    with tab_live:
        st.markdown(
            f'<div class="info-box">Tự động kéo dữ liệu mới nhất từ <strong>Yahoo Finance Live API ({TICKER})</strong> (cache 15 phút, tự lọc ngày nghỉ Volume=0 và bổ sung nến 1h nếu feed ngày trễ), khóa 5 phiên đóng cửa thực tế gần nhất (Lookback L=5) để dự báo {horizon} phiên tới theo cơ chế <strong>{mode_tag}</strong>, kèm khám phá Nến Nhật 5 năm.</div>',
            unsafe_allow_html=True,
        )

        col_btn1, col_btn2 = st.columns([1.4, 2.6])
        with col_btn1:
            if st.button("Làm mới ngay từ Yahoo Finance API"):
                load_live_ctr_data.clear()
                st.rerun()
        with col_btn2:
            if live_err:
                st.warning(f"{live_source_label} — {live_err}")
            else:
                st.success(f"Nguồn dữ liệu Live: {live_source_label} · Phiên mới nhất: {df_live.index[-1]:%Y-%m-%d} (Đóng cửa: {df_live['Close'].iloc[-1]:,.0f} đ)")

        # Market overview KPI strip (moved cleanly from former Tab 4)
        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        latest = df_live.iloc[-1]
        prev_close = float(df_live["Close"].iloc[-2])
        chg = float(latest["Close"]) - prev_close
        chg_pct = chg / prev_close * 100.0 if prev_close > 0 else 0.0
        col_c1.metric("Đóng cửa gần nhất", f"{latest['Close']:,.0f} đ", f"{chg:+,.0f} đ ({chg_pct:+.2f}%)")
        col_c2.metric("Biên độ ngày (Low - High)", f"{latest['Low']:,.0f} - {latest['High']:,.0f}")
        recent_252 = df_live.tail(252)
        col_c3.metric("Đỉnh / Đáy 52 tuần", f"{recent_252['High'].max():,.0f} / {recent_252['Low'].min():,.0f}")
        col_c4.metric("Khối lượng phiên cuối", f"{latest['Volume']:,.0f} CP")

        last5_df = df_live.tail(LOOKBACK)
        last5_dates = [d.strftime("%Y-%m-%d") for d in last5_df.index]
        default_prices = last5_df["Close"].values.astype(float)
        prev_before_5 = float(df_live["Close"].iloc[-LOOKBACK - 1]) if len(df_live) > LOOKBACK else default_prices[0]

        st.subheader("5 Phiên Đóng Cửa Thực Tế Từ Thị Trường (L = 5, Đơn vị VND · Khóa Chỉ Đọc)")
        price_cols = st.columns(LOOKBACK)
        for idx, col in enumerate(price_cols):
            with col:
                lbl = f"{last5_dates[idx]} (t-{LOOKBACK - 1 - idx})" if idx < LOOKBACK - 1 else f"{last5_dates[idx]} (t)"
                ref_prev = prev_before_5 if idx == 0 else default_prices[idx - 1]
                diff_v = default_prices[idx] - ref_prev
                diff_pct = (diff_v / ref_prev * 100.0) if ref_prev > 0 else 0.0
                col.metric(lbl, f"{default_prices[idx]:,.0f} đ", f"{diff_v:+,.0f} đ ({diff_pct:+.2f}%)")

        sim_whatif = st.checkbox(
            "Bật chế độ giả lập What-If (tùy chọn học thuật nếu muốn thử kịch bản giá giả định)",
            value=False,
        )
        if sim_whatif:
            sim_cols = st.columns(LOOKBACK)
            edited_prices = []
            for idx, col in enumerate(sim_cols):
                with col:
                    lbl = f"Giả lập {last5_dates[idx]}"
                    val = st.number_input(
                        lbl,
                        min_value=1000.0,
                        max_value=500000.0,
                        value=float(round(default_prices[idx], 0)),
                        step=100.0,
                        format="%.0f",
                        key=f"whatif_{last5_dates[-1]}_{idx}",
                    )
                    edited_prices.append(val)
            live_win = np.array(edited_prices, dtype=np.float64)
        else:
            live_win = default_prices.copy()

        live_ctx = np.concatenate([df_live["Close"].values[:-LOOKBACK], live_win])

        live_preds, live_profiles = predict_from_bundle_profiled(
            registry=registry,
            bundle_key=bundle_key,
            model_names=selected_models,
            window_5=live_win,
            causal_context_prices=live_ctx,
            horizon=horizon,
            recursive=use_recursive,
        )

        last_dt = df_live.index[-1]
        next_bdays = pd.DatetimeIndex([last_dt + BDay(i) for i in range(1, horizon + 1)])

        # Interactive window selector right on Live Tab (eliminates need for Tab 4 while keeping crisp y-scale)
        span_choice = st.radio(
            "Khung thời gian Nến Nhật hiển thị:",
            options=[
                "3 tháng gần nhất (~65 phiên)",
                "6 tháng gần nhất (~125 phiên)",
                "1 năm gần nhất (~252 phiên)",
                f"Toàn cảnh 5 năm ({len(df_live)} phiên · Rangeslider)",
            ],
            horizontal=True,
            index=0,
        )
        if span_choice.startswith("3 tháng"):
            n_slice, use_slider = 65, False
        elif span_choice.startswith("6 tháng"):
            n_slice, use_slider = 125, False
        elif span_choice.startswith("1 năm"):
            n_slice, use_slider = 252, True
        else:
            n_slice, use_slider = len(df_live), True

        hist_live_df = df_live.iloc[-n_slice:].copy()
        if sim_whatif:
            for k_idx, val_sim in enumerate(live_win):
                row_idx = hist_live_df.index[-LOOKBACK + k_idx]
                hist_live_df.loc[row_idx, "Close"] = val_sim
                hist_live_df.loc[row_idx, "High"] = max(float(hist_live_df.loc[row_idx, "High"]), float(val_sim))
                hist_live_df.loc[row_idx, "Low"] = min(float(hist_live_df.loc[row_idx, "Low"]), float(val_sim))

        ma20_full_live = df_live["Close"].rolling(20).mean() if show_ma20 else None
        ma50_full_live = df_live["Close"].rolling(50).mean() if show_ma50 else None
        p_t = float(live_win[-1])
        fig_live = build_forecast_ohlc_figure(
            hist_df=hist_live_df,
            win_start_dt=hist_live_df.index[-LOOKBACK],
            origin_dt=last_dt,
            future_dates=next_bdays,
            preds_map=live_preds,
            model_names=selected_models,
            model_colors=model_colors,
            chart_mode=chart_mode,
            title=f"CTR.VN Live Forecast ({mode_tag}) Từ {last_dt:%Y-%m-%d} -> {horizon} Phiên Tới",
            ma20_series=ma20_full_live.iloc[-n_slice:] if ma20_full_live is not None else None,
            ma50_series=ma50_full_live.iloc[-n_slice:] if ma50_full_live is not None else None,
            actual_future_df=None,
            hose_bounds=(p_t * 1.07, p_t * 0.93),
            show_rangeslider=use_slider,
        )
        st.plotly_chart(fig_live, width="stretch", theme="streamlit")

        st.subheader(f"Bảng Dự Báo Chi Tiết {horizon} Phiên Kế Tiếp ({mode_tag} · Phiên t = {p_t:,.0f} VND)")
        live_rows = []
        for h_idx in range(horizon):
            r = {"Bước": f"t+{h_idx + 1}", "Ngày dự kiến": next_bdays[h_idx].strftime("%Y-%m-%d")}
            for mname in selected_models:
                pv = live_preds[mname][h_idx]
                pct = (pv - p_t) / p_t * 100.0
                r[mname] = f"{pv:,.0f} đ ({pct:+.2f}%)"
            live_rows.append(r)
        st.dataframe(pd.DataFrame(live_rows), width="stretch", hide_index=True)

        st.subheader("Đo Thời Gian 1 Lần Lan Truyền / Tính Toán Trực Tiếp (ms) & Tài Nguyên Mô Hình")
        st.dataframe(pd.DataFrame(live_profiles), width="stretch", hide_index=True)

        with st.expander("Xem Bảng Dữ Liệu Thô OHLCV Gần Nhất Từ Thị Trường", expanded=False):
            n_rows_raw = st.slider("Số phiên gần nhất cần xem:", min_value=10, max_value=120, value=20, step=10)
            raw_view = df_live.tail(n_rows_raw).iloc[::-1].copy()
            raw_view.index = [d.strftime("%Y-%m-%d") for d in raw_view.index]
            raw_view = raw_view[["Open", "High", "Low", "Close", "Volume"]].round({"Open": 0, "High": 0, "Low": 0, "Close": 0, "Volume": 0})
            st.dataframe(raw_view, width="stretch")

        st.markdown(
            '<div class="warn-box"><strong>Lưu ý học thuật:</strong> Các mức dự báo trên được sinh trực tiếp từ checkpoint thực nghiệm trên dữ liệu lịch sử CTR.VN nhằm phục vụ nghiên cứu khoa học dữ liệu và minh họa thuật toán, không cấu thành khuyến nghị mua bán hay tư vấn đầu tư tài chính.</div>',
            unsafe_allow_html=True,
        )

    # ==========================================================
    # TAB 2: KIỂM ĐỊNH LỊCH SỬ (BACKTEST HOLDOUT TEST)
    # ==========================================================
    with tab_bt:
        bt_df = df_live if len(df_live) > n_dev + horizon else df
        bt_total = len(bt_df)
        c_vals = bt_df["Close"].values.astype(np.float64)
        feat_df = build_quantitative_features(bt_df, reduced=True)

        max_origin = bt_total - 1 - horizon
        min_origin = min(n_dev - 1, max_origin)

        st.markdown(
            f'<div class="info-box">Chọn ngày gốc (Origin) từ tập Holdout Test đến dữ liệu Live mới nhất (<strong>{bt_df.index[min_origin + 1]:%Y-%m-%d} đến {bt_df.index[-1]:%Y-%m-%d}</strong>) để kiểm chứng quỹ đạo dự báo ({mode_tag}) từ các checkpoint thực tế.</div>',
            unsafe_allow_html=True,
        )

        col_ctrl1, col_ctrl2 = st.columns([3, 1])
        with col_ctrl1:
            origin_pos = st.slider(
                "Chọn chỉ số phiên Origin (t) trên chuỗi Live + Holdout",
                min_value=int(min_origin),
                max_value=int(max_origin),
                value=int(max_origin),
                step=1,
            )
        origin_date = bt_df.index[origin_pos]
        with col_ctrl2:
            st.metric("Ngày Origin (t)", f"{origin_date:%Y-%m-%d}", f"Close: {c_vals[origin_pos]:,.0f} VND")

        win_start = origin_pos - LOOKBACK + 1
        win_prices = c_vals[win_start : origin_pos + 1]
        ctx_prices = c_vals[max(0, origin_pos - 119) : origin_pos + 1]
        actual_future = c_vals[origin_pos + 1 : origin_pos + 1 + horizon]
        future_dates = bt_df.index[origin_pos + 1 : origin_pos + 1 + horizon]

        preds_origin, bt_profiles = predict_from_bundle_profiled(
            registry=registry,
            bundle_key=bundle_key,
            model_names=selected_models,
            window_5=win_prices,
            causal_context_prices=ctx_prices,
            horizon=horizon,
            recursive=use_recursive,
        )

        hist_start = max(0, origin_pos - 39)
        hist_df = bt_df.iloc[hist_start : origin_pos + 1]
        ma20_full = bt_df["Close"].rolling(20).mean() if show_ma20 else None
        ma50_full = bt_df["Close"].rolling(50).mean() if show_ma50 else None
        actual_fut_df = bt_df.iloc[origin_pos + 1 : origin_pos + 1 + horizon]

        fig_bt = build_forecast_ohlc_figure(
            hist_df=hist_df,
            win_start_dt=bt_df.index[win_start],
            origin_dt=origin_date,
            future_dates=future_dates,
            preds_map=preds_origin,
            model_names=selected_models,
            model_colors=model_colors,
            chart_mode=chart_mode,
            title=f"CTR.VN Backtest ({mode_tag}) | Origin: {origin_date:%Y-%m-%d} | L=5 -> H={horizon}",
            ma20_series=ma20_full.iloc[hist_start : origin_pos + 1] if ma20_full is not None else None,
            ma50_series=ma50_full.iloc[hist_start : origin_pos + 1] if ma50_full is not None else None,
            actual_future_df=actual_fut_df,
        )
        st.plotly_chart(fig_bt, width="stretch", theme="streamlit")

        col_tbl1, col_tbl2 = st.columns([1.2, 1.8])
        with col_tbl1:
            st.subheader("Cửa Sổ L=5 & 4 Đặc Trưng Dừng I(0)")
            in_tbl = pd.DataFrame({
                "Ngày": [d.strftime("%Y-%m-%d") for d in bt_df.index[win_start : origin_pos + 1]],
                "Close (VND)": np.round(win_prices, 0),
                "log_return": np.round(feat_df["log_return"].iloc[win_start : origin_pos + 1].values, 5),
                "intraday_spread": np.round(feat_df["intraday_spread"].iloc[win_start : origin_pos + 1].values, 5),
                "volume_ratio": np.round(feat_df["volume_ratio"].iloc[win_start : origin_pos + 1].values, 4),
                "trend_dist_ma20": np.round(feat_df["trend_dist_ma20"].iloc[win_start : origin_pos + 1].values, 5),
            })
            st.dataframe(in_tbl, width="stretch", hide_index=True)

        with col_tbl2:
            st.subheader(f"Chi Tiết Dự Báo vs Thực Tế Tại Origin {origin_date:%Y-%m-%d}")
            rows_cmp = []
            for h_idx in range(horizon):
                row = {
                    "Bước": f"t+{h_idx + 1}",
                    "Ngày đích": future_dates[h_idx].strftime("%Y-%m-%d"),
                    "Thực tế (VND)": f"{actual_future[h_idx]:,.0f}",
                }
                for mname in selected_models:
                    pv = preds_origin[mname][h_idx]
                    err = pv - actual_future[h_idx]
                    row[f"{mname}"] = f"{pv:,.0f} ({err:+,.0f})"
                rows_cmp.append(row)
            st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)

        st.subheader(f"Hiệu Năng Toàn Tập Holdout Test ({mode_tag} · Gói {bundle_key})")
        if use_recursive and horizon > 1:
            df_cmp_all = load_published_csv("multistep_direct_vs_recursive.csv")
            sub_rec = df_cmp_all[(df_cmp_all["Horizon"] == f"H={horizon}") & (~df_cmp_all["Chiến Lược Đa Bước"].str.startswith("Direct"))]
            if not sub_rec.empty:
                st.dataframe(sub_rec[sub_rec["Mô Hình"].isin(selected_models)], width="stretch", hide_index=True)
        else:
            meta_rows = []
            for mname in selected_models:
                art_entry = registry[bundle_key][mname]
                m_info = art_entry.get("metrics", {})
                if not m_info:
                    art_path = ROOT_DIR / art_entry["path"]
                    if art_entry["path"].endswith(".json"):
                        m_info = json.loads(art_path.read_text(encoding="utf-8")).get("metrics", {})
                    elif art_entry["path"].endswith(".pt"):
                        ckpt = torch.load(art_path, map_location="cpu", weights_only=False)
                        m_info = ckpt.get("metrics", {})
                meta_rows.append({
                    "Mô Hình": mname,
                    "RMSE (VND)": m_info.get("RMSE", "-"),
                    "MAE (VND)": m_info.get("MAE", "-"),
                    "MAPE (%)": m_info.get("MAPE (%)", "-"),
                    "R2": m_info.get("R2", "-"),
                    "DA (%)": m_info.get("DA (%)", "-"),
                })
            st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)

        st.subheader("Độ Trễ Suy Luận Trực Tiếp (B=1, L=5) & Tài Nguyên Checkpoint Đang Nạp")
        st.dataframe(pd.DataFrame(bt_profiles), width="stretch", hide_index=True)

    # ==========================================================
    # TAB 3: TỔNG HỢP HIỆU NĂNG, TÀI NGUYÊN & EDA
    # ==========================================================
    with tab_bench:
        st.subheader("Bảng Số Liệu Thực Đo Trên CTR.VN (Lookback L = 5)")
        df_h1 = load_published_csv("h1_single_step_results.csv")
        df_exp = load_published_csv("h1_cv_expanding_results.csv")
        df_roll = load_published_csv("rolling_cv_th1_th2_results.csv")
        df_ms = load_published_csv("multistep_h5_h7_results.csv")
        df_rec_cmp = load_published_csv("multistep_direct_vs_recursive.csv")
        df_steps = load_published_csv("multistep_step_by_step_metrics.csv")
        df_bench_res = load_published_csv("model_benchmark_resources.csv")
        bench_env = load_benchmark_env()

        sub_choice = st.radio(
            "Chọn bảng kết quả công bố:",
            options=[
                "H=1 Single-Split 70/15/15 (Case Split 1)",
                "H=1 Expanding Window CV (Branch main - Case Split 2)",
                "H=1 Fixed Rolling Window CV (Branch rolling - Case Split 3)",
                "Đa bước H=5 và H=7 (Direct, Case Split 1)",
                "Đối chiếu Direct vs Recursive (4 cũ + 1 mới)",
                "Lan truyền sai số MAE từng bước h=1..7",
                "Benchmark Thời gian & Tài nguyên (4 Mô hình)",
            ],
            horizontal=True,
        )

        if "Single-Split" in sub_choice:
            st.dataframe(df_h1, width="stretch", hide_index=True)
        elif "Expanding" in sub_choice:
            st.dataframe(df_exp, width="stretch", hide_index=True)
        elif "Rolling" in sub_choice:
            st.dataframe(df_roll, width="stretch", hide_index=True)
        elif "Đa bước H=5" in sub_choice:
            st.dataframe(df_ms, width="stretch", hide_index=True)
        elif "Direct vs Recursive" in sub_choice:
            st.dataframe(df_rec_cmp, width="stretch", hide_index=True)
        elif "Benchmark" in sub_choice:
            if bench_env:
                hw = bench_env.get("hardware", {})
                st.caption(
                    f"Phần cứng thực đo: {hw.get('os', 'CPU')} · {bench_env.get('logical_cores', '?')} luồng CPU "
                    f"(PyTorch threads={bench_env.get('torch_num_threads', '?')}) · RAM hệ thống {bench_env.get('ram_total_gb', '?')} GB · "
                    f"RSS tiến trình {bench_env.get('process_rss_mb', '?')} MB · CUDA: {hw.get('cuda_available', False)}"
                )
            st.dataframe(df_bench_res, width="stretch", hide_index=True)
        else:
            st.dataframe(df_steps, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Trực Quan Hóa EDA, Đặc Trưng Rút Gọn & Đánh Giá Mô Hình")
        plot_catalog = {
            "EDA: Giá CTR.VN, MA20 & Log Return (±7% HOSE)": PUB_DIR / "plots" / "ctr_eda_price_ma20_logreturn.png",
            "EDA: Mùa vụ 5 phiên & PACF Log-Return (Cơ sở L=5)": PUB_DIR / "plots" / "ctr_eda_seasonal_pacf.png",
            "Feature Engineering: Kiểm toán đa cộng tuyến & 4 Đặc trưng rút gọn": PUB_DIR / "plots" / "ctr_feat_correlation_heatmap.png",
            "Feature Engineering: Động lực 4 đặc trưng dừng I(0)": PUB_DIR / "plots" / "ctr_feat_dynamics_4metrics.png",
            "H=1 Single-Split: Quỹ đạo Holdout Test": PUB_DIR / "plots" / "h1_single_step_trajectories.png",
            "H=1 Single-Split: Scatter Plot Thực tế vs Dự báo": PUB_DIR / "plots" / "h1_scatter_actual_vs_predicted.png",
            "H=1 Single-Split: Phân phối Phần dư Sai số": PUB_DIR / "plots" / "h1_residual_distribution.png",
            "H=1 (Expanding vs Rolling CV · Fold 3): Đường cong Học tập (Learning Curves)": PUB_DIR / "plots" / "h1_learning_curves.png",
            "CV Branch main: Heatmap Expanding Window (TH1 & TH2)": PUB_DIR / "plots" / "h1_cv_heatmap_summary.png",
            "CV Branch rolling: Heatmap Fixed Rolling Window (TH1 & TH2)": PUB_DIR / "plots" / "rolling_cv_heatmap_summary.png",
            "Đa bước H=5 & H=7: Quỹ đạo so sánh": PUB_DIR / "plots" / "multistep_h5_vs_h7_trajectories.png",
            "Đa bước H=5 & H=7: Suy giảm R2 theo chân trời": PUB_DIR / "plots" / "multistep_r2_h5_vs_h7_comparison.png",
            "Đa bước H=5 & H=7: Lan truyền sai số h=1..7": PUB_DIR / "plots" / "multistep_error_progression_by_step.png",
            "Đa bước: Đối chiếu Direct vs Recursive (4 cũ + 1 mới)": PUB_DIR / "plots" / "multistep_direct_vs_recursive_comparison.png",
            "Đa bước H=5 & H=7 (Expanding vs Rolling CV · Fold 3): Đường cong Học tập (Learning Curves)": PUB_DIR / "plots" / "multistep_learning_curves.png",
            "Benchmark Hiệu Năng Tính Toán & Tiêu Thụ Tài Nguyên (4 Mô Hình)": PUB_DIR / "plots" / "ctr_runtime_resource_benchmark.png",
        }
        chosen_plot = st.selectbox("Chọn biểu đồ cần xem chi tiết:", options=list(plot_catalog.keys()))
        plot_path = plot_catalog[chosen_plot]
        if plot_path.exists():
            st.image(str(plot_path), width="stretch")
        else:
            st.warning(f"Không tìm thấy biểu đồ: {plot_path}")


if __name__ == "__main__":
    main()
