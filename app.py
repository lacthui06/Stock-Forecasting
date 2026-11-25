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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
        color: #0f172a;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.0rem;
    }
    .info-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #2563eb;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }
    .warn-box {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-top: 0.75rem;
        font-size: 0.88rem;
        color: #78350f;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _normalize_price_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    req = ["Open", "High", "Low", "Close", "Volume"]
    return out.dropna(subset=req)


@st.cache_data(show_spinner=False)
def load_ctr_data() -> pd.DataFrame:
    if CSV_PATH.exists():
        raw = pd.read_csv(CSV_PATH, index_col=0)
        return _normalize_price_df(raw)
    hist = yf.Ticker(TICKER).history(period="5y", interval="1d", auto_adjust=False)
    return _normalize_price_df(hist)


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


def resolve_bundle_key(strategy_label: str, horizon: int) -> Tuple[str, Optional[str]]:
    note = None
    if strategy_label == "Single-Split Chronological (70/15/15)":
        prefix = "single_split"
    elif strategy_label == "Expanding Window CV (Branch main) - TH1 Cold":
        prefix = "expanding_th1"
    elif strategy_label == "Expanding Window CV (Branch main) - TH2 Warm":
        if horizon == 1:
            prefix = "expanding_th2"
        else:
            prefix = "expanding_th1"
            note = f"TH2 Warm Start được đánh giá chuyên biệt cho H=1; với H={horizon}, hệ thống sử dụng checkpoint Expanding Window Holdout (TH1)."
    elif strategy_label == "Rolling Window CV (Branch rolling) - TH1 Cold":
        prefix = "rolling_th1"
    else:
        if horizon == 1:
            prefix = "rolling_th2"
        else:
            prefix = "rolling_th1"
            note = f"TH2 Warm Start được đánh giá chuyên biệt cho H=1; với H={horizon}, hệ thống sử dụng checkpoint Rolling Window Holdout (TH1)."
    return f"{prefix}_h{horizon}", note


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
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Run genuine model inference + measure per-model single-pass latency (ms) and static footprint."""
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

    for mname in model_names:
        art = bundle[mname]
        art_path = ROOT_DIR / art["path"]
        disk_kb = os.path.getsize(art_path) / 1024.0 if art_path.exists() else 0.0

        if mname == "Linear Regression":
            lr_mod, tr_m, tr_s = load_linear_model(art["path"])
            t0 = time.perf_counter_ns()
            x_scaled = (win.reshape(1, -1) - tr_m) / tr_s
            p = lr_mod.predict(x_scaled) * tr_s + tr_m
            lat_ms = (time.perf_counter_ns() - t0) / 1e6
            preds[mname] = p.ravel()[:horizon].astype(np.float64)
            n_params = int(lr_mod.count_parameters())
            w_kb = (lr_mod.model.coef_.nbytes + lr_mod.model.intercept_.nbytes) / 1024.0
        elif mname == "ARIMA(5,1,0)":
            ar_res = load_arima_results(art["path"])
            t0 = time.perf_counter_ns()
            applied = ar_res.apply(ctx[-120:], refit=False)
            fc = np.asarray(applied.forecast(steps=horizon), dtype=np.float64).ravel()
            lat_ms = (time.perf_counter_ns() - t0) / 1e6
            preds[mname] = fc[:horizon]
            n_params = int(len(ar_res.params))
            w_kb = float(ar_res.params.nbytes) / 1024.0
        elif mname in ("LSTM", "1D-CNN"):
            t_mod = load_torch_model(art["path"], mname)
            t0 = time.perf_counter_ns()
            with torch.no_grad():
                p_ret = t_mod(torch.tensor(win_ret, dtype=torch.float32)).numpy().ravel()[:horizon]
                p_price = last_close * np.exp(p_ret)
            lat_ms = (time.perf_counter_ns() - t0) / 1e6
            preds[mname] = p_price
            n_params = int(t_mod.count_parameters())
            total_b = sum(p.numel() * p.element_size() for p in t_mod.parameters())
            total_b += sum(b.numel() * b.element_size() for b in t_mod.buffers())
            w_kb = total_b / 1024.0
        else:
            continue

        profiles.append({
            "Mô Hình": mname,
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
) -> Dict[str, np.ndarray]:
    """Run genuine model inference using saved weights on a 5-day window (plus causal context for ARIMA)."""
    preds, _ = predict_from_bundle_profiled(
        registry=registry,
        bundle_key=bundle_key,
        model_names=model_names,
        window_5=window_5,
        causal_context_prices=causal_context_prices,
        horizon=horizon,
    )
    return preds


def main() -> None:
    if "live_df_override" not in st.session_state:
        st.session_state["live_df_override"] = None

    df = st.session_state["live_df_override"] if st.session_state["live_df_override"] is not None else load_ctr_data()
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

        bundle_key, note_msg = resolve_bundle_key(strategy_label, horizon)
        if note_msg:
            st.info(note_msg)

        st.divider()
        st.subheader("Thông Số Snapshot CTR.VN")
        n_total = len(df)
        n_tr = int(n_total * 0.70)
        n_va = int(n_total * 0.15)
        n_dev = n_tr + n_va
        n_te = n_total - n_dev
        st.markdown(
            f"- **Tổng số phiên:** `{n_total}`\n"
            f"- **Giai đoạn:** `{df.index[0]:%Y-%m-%d}` đến `{df.index[-1]:%Y-%m-%d}`\n"
            f"- **Phân chia 70/15/15:** `{n_tr}` / `{n_va}` / `{n_te}`\n"
            f"- **4 đặc trưng rút gọn I(0):**\n"
            f"  1. `log_return`\n"
            f"  2. `intraday_spread`\n"
            f"  3. `volume_ratio`\n"
            f"  4. `trend_dist_ma20`"
        )

    tab_bt, tab_live, tab_bench = st.tabs([
        "1. Kiểm Định Holdout Test (Backtest)",
        "2. Dự Báo Phiên Tới (Live Forecast L=5)",
        "3. Bảng Hiệu Năng & Phân Tích EDA",
    ])

    model_colors = {
        "Linear Regression": "#2563eb",
        "ARIMA(5,1,0)": "#16a34a",
        "LSTM": "#d97706",
        "1D-CNN": "#dc2626",
    }

    # ==========================================================
    # TAB 1: BACKTEST TRÊN HOLDOUT TEST
    # ==========================================================
    with tab_bt:
        c_vals = df["Close"].values.astype(np.float64)
        feat_df = build_quantitative_features(df, reduced=True)

        min_origin = n_dev - 1
        max_origin = n_total - 1 - horizon

        st.markdown(
            f'<div class="info-box">Chọn ngày gốc (Origin) trong tập <strong>Holdout Test niêm phong ({df.index[n_dev]:%Y-%m-%d} đến {df.index[-1]:%Y-%m-%d})</strong> để xem trực tiếp cửa sổ đầu vào L=5 phiên và quỹ đạo dự báo H={horizon} ngày từ các checkpoint thực tế.</div>',
            unsafe_allow_html=True,
        )

        col_ctrl1, col_ctrl2 = st.columns([3, 1])
        with col_ctrl1:
            origin_pos = st.slider(
                "Chọn chỉ số phiên Origin (t) trên tập Test",
                min_value=int(min_origin),
                max_value=int(max_origin),
                value=int(max_origin),
                step=1,
            )
        origin_date = df.index[origin_pos]
        with col_ctrl2:
            st.metric("Ngày Origin (t)", f"{origin_date:%Y-%m-%d}", f"Close: {c_vals[origin_pos]:,.0f} VND")

        win_start = origin_pos - LOOKBACK + 1
        win_prices = c_vals[win_start : origin_pos + 1]
        ctx_prices = c_vals[max(0, origin_pos - 119) : origin_pos + 1]
        actual_future = c_vals[origin_pos + 1 : origin_pos + 1 + horizon]
        future_dates = df.index[origin_pos + 1 : origin_pos + 1 + horizon]

        preds_origin, bt_profiles = predict_from_bundle_profiled(
            registry=registry,
            bundle_key=bundle_key,
            model_names=selected_models,
            window_5=win_prices,
            causal_context_prices=ctx_prices,
            horizon=horizon,
        )

        # Plot Backtest Window + Forecasts
        hist_start = max(0, origin_pos - 19)
        hist_dates = df.index[hist_start : origin_pos + 1]
        hist_prices = c_vals[hist_start : origin_pos + 1]

        fig, ax = plt.subplots(figsize=(13.5, 5.0), dpi=160)
        ax.axvspan(df.index[win_start], df.index[origin_pos], color="#dbeafe", alpha=0.55, label="Cửa sổ đầu vào L=5 phiên")
        ax.plot(hist_dates, hist_prices, "o-", color="#0f172a", lw=2.0, markersize=4, label="Giá lịch sử CTR.VN")

        anchor_dates = pd.DatetimeIndex([origin_date]).append(future_dates)
        anchor_actual = np.concatenate([[c_vals[origin_pos]], actual_future])
        ax.plot(anchor_dates, anchor_actual, "s-", color="#000000", lw=2.3, markersize=6, label="Giá Thực Tế (Actual)")

        for mname in selected_models:
            anchor_pred = np.concatenate([[c_vals[origin_pos]], preds_origin[mname]])
            ax.plot(anchor_dates, anchor_pred, marker="o", linestyle="--", lw=1.9, color=model_colors[mname], label=f"Dự báo {mname}")

        ax.axvline(origin_date, color="#dc2626", linestyle=":", lw=1.5, label=f"Điểm cắt Origin ({origin_date:%Y-%m-%d})")
        ax.set_title(f"CTR.VN Holdout Backtest | Origin: {origin_date:%Y-%m-%d} | Lookback L=5 -> Chân trời H={horizon}", fontsize=12.5, fontweight="bold")
        ax.set_ylabel("Giá Đóng Cửa (VND)")
        ax.set_xlabel("Ngày Giao Dịch")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.8, frameon=True)
        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        col_tbl1, col_tbl2 = st.columns([1.2, 1.8])
        with col_tbl1:
            st.subheader("Cửa Sổ L=5 & 4 Đặc Trưng Dừng I(0)")
            in_tbl = pd.DataFrame({
                "Ngày": [d.strftime("%Y-%m-%d") for d in df.index[win_start : origin_pos + 1]],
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

        st.subheader(f"Hiệu Năng Toàn Tập Holdout Test Của Gói Checkpoint ({bundle_key})")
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
    # TAB 2: DỰ BÁO PHIÊN TỚI (LIVE FORECAST)
    # ==========================================================
    with tab_live:
        st.markdown(
            f'<div class="info-box">Sử dụng 5 phiên đóng cửa gần nhất làm đầu vào (Lookback L=5) để dự báo trực tiếp {horizon} phiên giao dịch tiếp theo cho <strong>CTR.VN</strong> bằng các mô hình đã huấn luyện.</div>',
            unsafe_allow_html=True,
        )

        col_btn1, col_btn2 = st.columns([1.4, 2.6])
        with col_btn1:
            if st.button("Cập nhật giá CTR.VN mới nhất từ Yahoo Finance"):
                with st.spinner("Đang tải dữ liệu CTR.VN từ Yahoo Finance..."):
                    try:
                        fresh = yf.Ticker(TICKER).history(period="5y", interval="1d", auto_adjust=False)
                        if fresh.empty or len(fresh) < 60:
                            st.error("Yahoo Finance trả về dữ liệu rỗng hoặc không đủ 60 phiên.")
                        else:
                            fresh_clean = _normalize_price_df(fresh)
                            st.session_state["live_df_override"] = fresh_clean
                            st.success(f"Đã cập nhật {len(fresh_clean)} phiên đến ngày {fresh_clean.index[-1]:%Y-%m-%d}.")
                            df = fresh_clean
                    except Exception as exc:
                        st.warning(f"Không thể kết nối Yahoo Finance ({exc}). Tiếp tục dùng bản snapshot cục bộ.")

        last5_df = df.tail(LOOKBACK)
        last5_dates = [d.strftime("%Y-%m-%d") for d in last5_df.index]
        default_prices = last5_df["Close"].values.astype(float)

        st.subheader("Điều Chỉnh / Xác Nhận 5 Giá Đóng Cửa Đầu Vào (L = 5, Đơn vị VND)")
        price_cols = st.columns(LOOKBACK)
        edited_prices = []
        for idx, col in enumerate(price_cols):
            with col:
                lbl = f"{last5_dates[idx]} (t-{LOOKBACK - 1 - idx})" if idx < LOOKBACK - 1 else f"{last5_dates[idx]} (t)"
                val = st.number_input(
                    lbl,
                    min_value=1000.0,
                    max_value=500000.0,
                    value=float(round(default_prices[idx], 0)),
                    step=100.0,
                    format="%.0f",
                    key=f"live_p_{idx}",
                )
                edited_prices.append(val)

        live_win = np.array(edited_prices, dtype=np.float64)
        live_ctx = np.concatenate([df["Close"].values[:-LOOKBACK], live_win])

        live_preds, live_profiles = predict_from_bundle_profiled(
            registry=registry,
            bundle_key=bundle_key,
            model_names=selected_models,
            window_5=live_win,
            causal_context_prices=live_ctx,
            horizon=horizon,
        )

        last_dt = df.index[-1]
        next_bdays = pd.DatetimeIndex([last_dt + BDay(i) for i in range(1, horizon + 1)])

        # Plot 20 recent sessions + forecast fan
        hist_15_dates = df.index[-15:]
        hist_15_vals = np.concatenate([df["Close"].values[-15:-LOOKBACK], live_win])

        fig_live, ax_live = plt.subplots(figsize=(13.5, 4.9), dpi=160)
        ax_live.axvspan(hist_15_dates[-LOOKBACK], hist_15_dates[-1], color="#dbeafe", alpha=0.55, label="Đầu vào L=5 phiên")
        ax_live.plot(hist_15_dates, hist_15_vals, "o-", color="#0f172a", lw=2.2, markersize=5, label="Lịch sử / Đầu vào CTR.VN")

        anchor_d = pd.DatetimeIndex([last_dt]).append(next_bdays)
        for mname in selected_models:
            anchor_p = np.concatenate([[live_win[-1]], live_preds[mname]])
            ax_live.plot(anchor_d, anchor_p, marker="^", linestyle="--", lw=2.1, color=model_colors[mname], label=f"Dự báo {mname}")

        # Plot HOSE +-7% reference bounds for t+1
        p_t = live_win[-1]
        ax_live.axhline(p_t * 1.07, color="#dc2626", linestyle=":", lw=1.0, alpha=0.6, label=f"Tham chiếu trần +7% ngày t+1 ({p_t*1.07:,.0f})")
        ax_live.axhline(p_t * 0.93, color="#16a34a", linestyle=":", lw=1.0, alpha=0.6, label=f"Tham chiếu sàn -7% ngày t+1 ({p_t*0.93:,.0f})")

        ax_live.set_title(f"CTR.VN Live Forecast Từ Ngày {last_dt:%Y-%m-%d} -> {horizon} Phiên Giao Dịch Tiếp Theo", fontsize=12.5, fontweight="bold")
        ax_live.set_ylabel("Giá Đóng Cửa (VND)")
        ax_live.set_xlabel("Ngày Giao Dịch Dự Kiến (Ngày Làm Việc)")
        ax_live.grid(True, linestyle="--", alpha=0.35)
        ax_live.legend(loc="best", fontsize=8.5, frameon=True, ncol=2)
        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(fig_live)
        plt.close(fig_live)

        st.subheader(f"Bảng Dự Báo Chi Tiết {horizon} Phiên Kế Tiếp (So với phiên t = {p_t:,.0f} VND)")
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

        st.markdown(
            '<div class="warn-box"><strong>Lưu ý học thuật:</strong> Các mức dự báo trên được sinh trực tiếp từ checkpoint thực nghiệm trên dữ liệu lịch sử CTR.VN nhằm phục vụ nghiên cứu khoa học dữ liệu và minh họa thuật toán, không cấu thành khuyến nghị mua bán hay tư vấn đầu tư tài chính.</div>',
            unsafe_allow_html=True,
        )

    # ==========================================================
    # TAB 3: TỔNG HỢP HIỆU NĂNG & EDA
    # ==========================================================
    with tab_bench:
        st.subheader("Bảng Số Liệu Thực Đo Trên CTR.VN (Lookback L = 5)")
        df_h1 = load_published_csv("h1_single_step_results.csv")
        df_exp = load_published_csv("expanding_cv_th1_th2_results.csv")
        df_roll = load_published_csv("rolling_cv_th1_th2_results.csv")
        df_ms = load_published_csv("multistep_h5_h7_results.csv")
        df_steps = load_published_csv("multistep_step_by_step_metrics.csv")
        df_bench_res = load_published_csv("model_benchmark_resources.csv")
        bench_env = load_benchmark_env()

        sub_choice = st.radio(
            "Chọn bảng kết quả công bố:",
            options=[
                "H=1 Single-Split 70/15/15 (Case Split 1)",
                "H=1 Expanding Window CV (Branch main - Case Split 2)",
                "H=1 Fixed Rolling Window CV (Branch rolling - Case Split 3)",
                "Đa bước H=5 và H=7 (Case Split 1)",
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
        elif "Đa bước" in sub_choice:
            st.dataframe(df_ms, width="stretch", hide_index=True)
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
            "CV Branch main: Heatmap Expanding Window (TH1 & TH2)": PUB_DIR / "plots" / "h1_cv_heatmap_summary.png",
            "CV Branch rolling: Heatmap Fixed Rolling Window (TH1 & TH2)": PUB_DIR / "plots" / "rolling_cv_heatmap_summary.png",
            "Đa bước H=5 & H=7: Quỹ đạo so sánh": PUB_DIR / "plots" / "multistep_h5_vs_h7_trajectories.png",
            "Đa bước H=5 & H=7: Suy giảm R2 theo chân trời": PUB_DIR / "plots" / "multistep_r2_h5_vs_h7_comparison.png",
            "Đa bước H=5 & H=7: Lan truyền sai số h=1..7": PUB_DIR / "plots" / "multistep_error_progression_by_step.png",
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
