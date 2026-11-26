"""
Thực nghiệm đối chiếu đa bước: Direct Multi-Output vs. Recursive Cuốn chiếu ("4 cũ + 1 mới lặp H lần")
trên CTR.VN (L = 5, H in {5, 7}) sử dụng chính các checkpoint đã xuất bản tại outputs/published/models/.

Sinh ra:
- outputs/published/multistep_direct_vs_recursive.csv
- outputs/published/plots/multistep_direct_vs_recursive_comparison.png
"""

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from statsmodels.tsa.arima.model import ARIMAResults

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.metrics import calculate_metrics
from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.predict.forecaster import rollout_linear_recursive, rollout_torch_logreturn_recursive

TICKER = "CTR.VN"
L = 5
HORIZONS = [5, 7]
MODELS_ORDER = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]


def make_w(series: np.ndarray, lookback: int, horizon: int):
    X, Y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        Y.append(series[i + lookback : i + lookback + horizon])
    return np.array(X), np.array(Y)


def load_lr_ckpt(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    mod = LinearRegressionBaseline(lookback=payload["lookback"], horizon=payload["horizon"])
    mod.model.coef_ = np.array(payload["coef"], dtype=np.float64)
    mod.model.intercept_ = np.array(payload["intercept"], dtype=np.float64)
    mod.is_fitted = True
    return mod, float(payload["tr_mean"]), float(payload["tr_std"])


def load_torch_ckpt(path: Path, kind: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    if kind == "LSTM":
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


def measure_latency_ms(fn, warmup: int = 10, repeats: int = 100) -> float:
    for _ in range(warmup):
        fn()
    arr = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        arr.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.percentile(arr, 50))


def make_comparison_plot(df_cmp: pd.DataFrame, step_curves: dict, out_path: Path) -> None:
    plt.rcParams["figure.autolayout"] = False
    fig = plt.figure(figsize=(16.5, 11.0), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.20, top=0.80, bottom=0.08, left=0.07, right=0.97)

    ax_h5 = fig.add_subplot(gs[0, 0])
    ax_h7 = fig.add_subplot(gs[0, 1])
    ax_steps = fig.add_subplot(gs[1, :])

    x = np.arange(len(MODELS_ORDER))
    w = 0.34

    for ax, horizon in [(ax_h5, 5), (ax_h7, 7)]:
        sub = df_cmp[df_cmp["Horizon"] == f"H={horizon}"]
        mae_dir, mae_rec, mae_ar = [], [], []
        all_vals = []
        bars_to_label = []

        for idx, m in enumerate(MODELS_ORDER):
            if m == "ARIMA(5,1,0)":
                r_row = sub[(sub["Mô Hình"] == m)]
                val = float(r_row["MAE (VND)"].values[0])
                all_vals.append(val)
                bar_ar = ax.bar([idx], [val], w * 1.15, label="ARIMA(5,1,0) (Kalman Recursive tự nhiên)" if horizon == 5 else "", color="#16a34a", alpha=0.88, hatch="..")
                bars_to_label.extend(list(bar_ar))
            else:
                d_row = sub[(sub["Mô Hình"] == m) & (sub["Chiến Lược Đa Bước"] == "Direct Multi-Output")]
                r_row = sub[(sub["Mô Hình"] == m) & (sub["Chiến Lược Đa Bước"].str.startswith("Recursive"))]
                vd = float(d_row["MAE (VND)"].values[0])
                vr = float(r_row["MAE (VND)"].values[0])
                all_vals.extend([vd, vr])
                b1 = ax.bar([idx - w / 2], [vd], w, label="Direct (Xuất thẳng H bước)" if (horizon == 5 and idx == 0) else "", color="#2563eb", alpha=0.88)
                b2 = ax.bar([idx + w / 2], [vr], w, label="Recursive (4 cũ + 1 mới lặp H lần)" if (horizon == 5 and idx == 0) else "", color="#ea580c", alpha=0.88, hatch="//", edgecolor="white")
                bars_to_label.extend(list(b1) + list(b2))

        y_min = min(all_vals) * 0.72
        y_max = max(all_vals) * 1.18
        ax.set_ylim(y_min, y_max)

        for b in bars_to_label:
            v = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (y_max - y_min) * 0.015,
                f"{v:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#0f172a",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS_ORDER, fontsize=10, fontweight="bold")
        ax.set_ylabel("MAE Holdout Test (VND)", fontsize=10, fontweight="bold")
        ax.set_title(f"Chân trời H={horizon}: MAE Direct vs Recursive (Thấp hơn là tốt hơn)", fontsize=11.6, fontweight="bold", pad=12)
        ax.grid(True, linestyle="--", alpha=0.35, axis="y")

    h_leg, l_leg = ax_h5.get_legend_handles_labels()
    fig.legend(h_leg, l_leg, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=3, fontsize=9.8, frameon=True)

    # Bottom Panel: Step-by-step MAE progression h=1..7 (Direct solid vs Recursive dashed)
    steps_x = np.arange(1, 8)
    m_colors = {"Linear Regression": "#2563eb", "LSTM": "#d97706", "1D-CNN": "#dc2626", "ARIMA(5,1,0)": "#16a34a"}
    for m in ["Linear Regression", "LSTM", "1D-CNN"]:
        ax_steps.plot(steps_x, step_curves[f"{m}|Direct"], marker="o", lw=2.1, color=m_colors[m], linestyle="-", label=f"{m} (Direct)")
        ax_steps.plot(steps_x, step_curves[f"{m}|Recursive"], marker="s", lw=2.0, color=m_colors[m], linestyle="--", alpha=0.85, label=f"{m} (Recursive 4 cũ + 1 mới)")
    ax_steps.plot(steps_x, step_curves["ARIMA(5,1,0)|Recursive"], marker="^", lw=2.2, color=m_colors["ARIMA(5,1,0)"], linestyle=":", label="ARIMA(5,1,0) (Kalman Recursive)")

    ax_steps.set_xticks(steps_x)
    ax_steps.set_xticklabels([f"Bước h={i}" for i in steps_x], fontweight="bold", fontsize=10)
    ax_steps.set_ylabel("MAE Từng Bước (VND)", fontsize=10, fontweight="bold")
    ax_steps.set_title("Lan Truyền Sai Số Tích Lũy Từ Bước h=1 -> h=7: Direct (Nét Liền) vs Recursive (Nét Đứt)", fontsize=12, fontweight="bold", pad=12)
    ax_steps.grid(True, linestyle="--", alpha=0.38)
    ax_steps.legend(loc="upper left", ncol=2, fontsize=8.8, frameon=True)

    fig.suptitle("CTR.VN (L=5) — Đối Chiếu Đa Bước: Direct Multi-Output vs. Recursive Cuốn Chiếu", fontsize=14.5, fontweight="bold", y=0.965)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_raw = pd.read_csv(ROOT_DIR / "data" / "raw" / f"{TICKER}.csv", index_col=0, parse_dates=True).dropna()
    c_vals = df_raw["Close"].values.astype(np.float64)
    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_dev = n_tr + n_va

    reg_path = ROOT_DIR / "outputs" / "published" / "models" / "registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8"))

    # Load H=1 checkpoints once for exact Recursive Rollout
    b1 = registry["single_split_h1"]
    lr_h1, tr_m1, tr_s1 = load_lr_ckpt(ROOT_DIR / b1["Linear Regression"]["path"])
    lstm_h1 = load_torch_ckpt(ROOT_DIR / b1["LSTM"]["path"], "LSTM")
    cnn_h1 = load_torch_ckpt(ROOT_DIR / b1["1D-CNN"]["path"], "1D-CNN")

    rows = []
    step_curves = {}

    for H_val in HORIZONS:
        ev_series = c_vals[n_dev - L : n]
        X_te, Y_te = make_w(ev_series, L, H_val)
        y_real_flat = Y_te.ravel()
        y_orig_flat = np.repeat(X_te[:, -1], H_val)
        single_win = X_te[-1]

        b_dir = registry[f"single_split_h{H_val}"]

        # 1. Linear Regression: Direct vs Recursive
        lr_dir, tr_md, tr_sd = load_lr_ckpt(ROOT_DIR / b_dir["Linear Regression"]["path"])
        p_lr_dir = lr_dir.predict((X_te - tr_md) / tr_sd) * tr_sd + tr_md
        lat_lr_dir = measure_latency_ms(lambda: lr_dir.predict((single_win.reshape(1, -1) - tr_md) / tr_sd) * tr_sd + tr_md, warmup=15, repeats=200)

        p_lr_rec = rollout_linear_recursive(lr_h1, X_te, tr_m1, tr_s1, steps=H_val)
        lat_lr_rec = measure_latency_ms(lambda: rollout_linear_recursive(lr_h1, single_win, tr_m1, tr_s1, steps=H_val), warmup=15, repeats=200)

        # 2. LSTM: Direct vs Recursive
        lstm_dir = load_torch_ckpt(ROOT_DIR / b_dir["LSTM"]["path"], "LSTM")
        X_te_ret = np.log(X_te[:, 1:] / X_te[:, :-1])[:, :, np.newaxis]
        with torch.no_grad():
            p_lstm_dir = X_te[:, -1:] * np.exp(lstm_dir(torch.tensor(X_te_ret).float()).numpy())
        single_ret = X_te_ret[-1:]
        single_last = float(single_win[-1])
        lat_lstm_dir = measure_latency_ms(lambda: single_last * np.exp(lstm_dir(torch.tensor(single_ret).float()).detach().numpy()), warmup=15, repeats=150)

        p_lstm_rec = rollout_torch_logreturn_recursive(lstm_h1, X_te, steps=H_val)
        lat_lstm_rec = measure_latency_ms(lambda: rollout_torch_logreturn_recursive(lstm_h1, single_win, steps=H_val), warmup=15, repeats=150)

        # 3. 1D-CNN: Direct vs Recursive
        cnn_dir = load_torch_ckpt(ROOT_DIR / b_dir["1D-CNN"]["path"], "1D-CNN")
        with torch.no_grad():
            p_cnn_dir = X_te[:, -1:] * np.exp(cnn_dir(torch.tensor(X_te_ret).float()).numpy())
        lat_cnn_dir = measure_latency_ms(lambda: single_last * np.exp(cnn_dir(torch.tensor(single_ret).float()).detach().numpy()), warmup=15, repeats=150)

        p_cnn_rec = rollout_torch_logreturn_recursive(cnn_h1, X_te, steps=H_val)
        lat_cnn_rec = measure_latency_ms(lambda: rollout_torch_logreturn_recursive(cnn_h1, single_win, steps=H_val), warmup=15, repeats=150)

        # 4. ARIMA(5,1,0): Kalman Native Recursive
        ar_wrap = ArimaBaseline(order=(5, 1, 0), horizon=H_val)
        ar_wrap.results = ARIMAResults.load(str(ROOT_DIR / b_dir["ARIMA(5,1,0)"]["path"]))
        ar_wrap.is_fitted = True
        p_ar_rec = ar_wrap.predict_rolling(c_vals, fit_end_idx=n_tr, eval_start_idx=n_dev, eval_end_idx=n, horizon=H_val)[:, :H_val]
        ctx_120 = c_vals[-H_val - 120 : -H_val]
        lat_ar_rec = measure_latency_ms(lambda: ar_wrap.results.apply(ctx_120, refit=False).forecast(steps=H_val), warmup=5, repeats=35)

        eval_pairs = [
            ("Linear Regression", "Direct Multi-Output", p_lr_dir, lat_lr_dir),
            ("Linear Regression", "Recursive (4 cũ + 1 mới)", p_lr_rec, lat_lr_rec),
            ("ARIMA(5,1,0)", "Recursive (Kalman/AR tự nhiên)", p_ar_rec, lat_ar_rec),
            ("LSTM", "Direct Multi-Output", p_lstm_dir, lat_lstm_dir),
            ("LSTM", "Recursive (4 cũ + 1 mới)", p_lstm_rec, lat_lstm_rec),
            ("1D-CNN", "Direct Multi-Output", p_cnn_dir, lat_cnn_dir),
            ("1D-CNN", "Recursive (4 cũ + 1 mới)", p_cnn_rec, lat_cnn_rec),
        ]

        for mname, mode_lbl, pred_mat, lat_ms in eval_pairs:
            met = calculate_metrics(y_real_flat, pred_mat.ravel(), y_orig_flat)
            rows.append({
                "Horizon": f"H={H_val}",
                "Mô Hình": mname,
                "Chiến Lược Đa Bước": mode_lbl,
                "RMSE (VND)": round(met.rmse, 3),
                "MAE (VND)": round(met.mae, 3),
                "MAPE (%)": round(met.mape, 2),
                "R2": round(met.r2, 3),
                "DA (%)": round(met.directional_accuracy, 2),
                "Độ Trễ 1 Lần P50 (ms)": round(lat_ms, 4),
            })

            if H_val == 7:
                key_c = f"{mname}|{'Direct' if mode_lbl.startswith('Direct') else 'Recursive'}"
                step_curves[key_c] = [float(np.mean(np.abs(Y_te[:, s] - pred_mat[:, s]))) for s in range(7)]

    df_out = pd.DataFrame(rows)
    csv_path = ROOT_DIR / "outputs" / "published" / "multistep_direct_vs_recursive.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    plot_path = ROOT_DIR / "outputs" / "published" / "plots" / "multistep_direct_vs_recursive_comparison.png"
    make_comparison_plot(df_out, step_curves, plot_path)

    print("Saved CSV:", csv_path)
    print("Saved Plot:", plot_path)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
