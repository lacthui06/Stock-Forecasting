# -*- coding: utf-8 -*-
"""
Thực nghiệm Đối chứng 3 Case Đầu vào (Input Feature Ablation Study) trên CTR.VN (L=5, H in {1, 5, 7}):
1. 1F: log_return (input_dim=1, Chính thức)
2. 4F: 4 Đặc trưng trực giao I(0) (input_dim=4: log_return, intraday_spread, volume_ratio, trend_dist_ma20)
3. 1F: Close (Giá gốc đơn biến C, MinMaxScaler fit trên Train, input_dim=1)

Xuất ra:
- outputs/published/input_ablation_results.csv
- outputs/published/plots/ctr_input_ablation_comparison.png
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.features import build_quantitative_features
from src.evaluation.metrics import calculate_metrics
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster

TICKER = "CTR.VN"
L = 5
HORIZONS = [1, 5, 7]


def make_w(series: np.ndarray, lookback: int, horizon: int):
    X, Y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        Y.append(series[i + lookback : i + lookback + horizon])
    return np.array(X), np.array(Y)


def make_mv_w(f_arr: np.ndarray, c_arr: np.ndarray, s: int, e: int, horizon: int):
    X, Y_ret, P0, Y_real = [], [], [], []
    for i in range(s, e - L - horizon + 1):
        X.append(f_arr[i : i + L])
        p_t = c_arr[i + L - 1]
        P0.append(p_t)
        Y_real.append(c_arr[i + L : i + L + horizon])
        Y_ret.append(np.log(c_arr[i + L : i + L + horizon] / p_t))
    return np.array(X), np.array(Y_ret), np.array(P0)[:, None], np.array(Y_real)


def train_dl(model: nn.Module, X_tr: np.ndarray, Y_tr: np.ndarray, epochs: int = 20, lr: float = 0.005, seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.HuberLoss()
    ldr = DataLoader(TensorDataset(torch.tensor(X_tr).float(), torch.tensor(Y_tr).float()), batch_size=32, shuffle=True)
    model.train()
    for _ in range(epochs):
        for bx, by in ldr:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
    model.eval()
    return model


def main() -> None:
    df = pd.read_csv(ROOT_DIR / "data" / "raw" / f"{TICKER}.csv", index_col=0, parse_dates=True).dropna()
    c = df["Close"].values.astype(np.float64)
    feat_4f = build_quantitative_features(df, reduced=True).values.astype(np.float64)

    n = len(c)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_dev = n_tr + n_va

    # Scaler cho 4F (fit trên Train [0..n_tr])
    sc_4f = StandardScaler().fit(feat_4f[:n_tr])
    feat_4f_sc = sc_4f.transform(feat_4f)

    # Scaler cho Close thô C (fit trên Train [0..n_tr])
    sc_c = MinMaxScaler().fit(c[:n_tr].reshape(-1, 1))
    c_sc = sc_c.transform(c.reshape(-1, 1)).ravel()

    rows = []
    for H in HORIZONS:
        # ---- Case 1: 1F log_return (input_dim=1) ----
        X_tr_c, Y_tr_c = make_w(c[:n_tr], L, H)
        X_te_c, Y_te_c = make_w(c[n_dev - L : n], L, H)
        X_tr_r = np.log(X_tr_c[:, 1:] / X_tr_c[:, :-1])[:, :, np.newaxis]
        Y_tr_r = np.log(Y_tr_c / X_tr_c[:, -1:])
        X_te_r = np.log(X_te_c[:, 1:] / X_te_c[:, :-1])[:, :, np.newaxis]
        y_real = Y_te_c.ravel()
        y_orig = np.repeat(X_te_c[:, -1], H)

        for mname, mod in [
            ("LSTM", LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H)),
            ("1D-CNN", CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=H)),
        ]:
            mod = train_dl(mod, X_tr_r, Y_tr_r)
            with torch.no_grad():
                pr = mod(torch.tensor(X_te_r).float()).numpy()
            pred = (X_te_c[:, -1:] * np.exp(pr)).ravel()
            met = calculate_metrics(y_real, pred, y_orig)
            rows.append(
                {
                    "Horizon": f"H={H}",
                    "Case Đầu Vào": "1F: log_return (input_dim=1)",
                    "Mô Hình": mname,
                    "RMSE": round(met.rmse, 3),
                    "MAE": round(met.mae, 3),
                    "MAPE (%)": round(met.mape, 2),
                    "R2": round(met.r2, 3),
                    "DA (%)": round(met.directional_accuracy, 2),
                }
            )

        # ---- Case 2: 4F đặc trưng I(0) (input_dim=4) ----
        X_tr_4, Y_tr_4, _, _ = make_mv_w(feat_4f_sc, c, 0, n_tr, H)
        X_te_4, _, P0_4, Y_te_4 = make_mv_w(feat_4f_sc, c, n_dev - L, n, H)
        y_real_4 = Y_te_4.ravel()
        y_orig_4 = np.repeat(P0_4.ravel(), H)

        for mname, mod in [
            ("LSTM", LSTMForecaster(input_dim=4, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H)),
            ("1D-CNN", CNN1DForecaster(input_dim=4, channels=32, kernel_size=3, dropout=0.1, horizon=H)),
        ]:
            mod = train_dl(mod, X_tr_4, Y_tr_4)
            with torch.no_grad():
                pr = mod(torch.tensor(X_te_4).float()).numpy()
            pred = (P0_4 * np.exp(pr)).ravel()
            met = calculate_metrics(y_real_4, pred, y_orig_4)
            rows.append(
                {
                    "Horizon": f"H={H}",
                    "Case Đầu Vào": "4F: 4 Đặc trưng I(0) (input_dim=4)",
                    "Mô Hình": mname,
                    "RMSE": round(met.rmse, 3),
                    "MAE": round(met.mae, 3),
                    "MAPE (%)": round(met.mape, 2),
                    "R2": round(met.r2, 3),
                    "DA (%)": round(met.directional_accuracy, 2),
                }
            )

        # ---- Case 3: 1F Close gốc C (MinMaxScaler, input_dim=1) ----
        X_tr_sc, Y_tr_sc = make_w(c_sc[:n_tr], L, H)
        X_te_sc, _ = make_w(c_sc[n_dev - L : n], L, H)
        X_tr_sc = X_tr_sc[:, :, np.newaxis]
        X_te_sc = X_te_sc[:, :, np.newaxis]

        for mname, mod in [
            ("LSTM", LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H)),
            ("1D-CNN", CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=H)),
        ]:
            mod = train_dl(mod, X_tr_sc, Y_tr_sc)
            with torch.no_grad():
                p_sc = mod(torch.tensor(X_te_sc).float()).numpy()
            pred = sc_c.inverse_transform(p_sc.reshape(-1, 1)).ravel()
            met = calculate_metrics(y_real, pred, y_orig)
            rows.append(
                {
                    "Horizon": f"H={H}",
                    "Case Đầu Vào": "1F: Close gốc C (MinMaxScaler)",
                    "Mô Hình": mname,
                    "RMSE": round(met.rmse, 3),
                    "MAE": round(met.mae, 3),
                    "MAPE (%)": round(met.mape, 2),
                    "R2": round(met.r2, 3),
                    "DA (%)": round(met.directional_accuracy, 2),
                }
            )

    pub_dir = ROOT_DIR / "outputs" / "published"
    plots_dir = pub_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df_ab = pd.DataFrame(rows)
    csv_path = pub_dir / "input_ablation_results.csv"
    df_ab.to_csv(csv_path, index=False, encoding="utf-8")
    print(df_ab.to_string(index=False))

    # Plot 3 Case Feature Comparison
    horizons_lbl = ["H=1", "H=5", "H=7"]
    cases = [
        ("1F: log_return (input_dim=1)", "1F: log_return (Chính thức)", "#16a34a"),
        ("4F: 4 Đặc trưng I(0) (input_dim=4)", "4F: 4 Đặc trưng I(0)", "#2563eb"),
        ("1F: Close gốc C (MinMaxScaler)", "1F: Close gốc C (MinMaxScaler)", "#dc2626"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=200, sharey=True)
    x = np.arange(len(horizons_lbl))
    w = 0.25

    all_r2 = df_ab["R2"].values
    ymin = min(-0.2, float(all_r2.min()) - 0.14)

    for ax, mname in [(axes[0], "LSTM"), (axes[1], "1D-CNN")]:
        for idx, (ckey, clbl, col) in enumerate(cases):
            vals = [float(df_ab[(df_ab["Horizon"] == h) & (df_ab["Case Đầu Vào"] == ckey) & (df_ab["Mô Hình"] == mname)]["R2"].values[0]) for h in horizons_lbl]
            offset = (idx - 1) * w
            bars = ax.bar(x + offset, vals, w, label=clbl if mname == "LSTM" else "", color=col)
            for b in bars:
                v = b.get_height()
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + (0.02 if v >= 0 else -0.04),
                    f"{v:.3f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=8.8,
                    fontweight="bold",
                )
        ax.axhline(0, color="#334155", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(horizons_lbl, fontsize=11, fontweight="bold")
        ax.set_title(f"{mname}Forecaster — R² theo 3 Case Đầu vào", fontsize=12, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.4, axis="y")

    axes[0].set_ylabel("R² Score (Holdout Test)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(ymin, 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, fontsize=9.5, frameon=True)
    fig.suptitle("CTR.VN (L=5) — Đối chứng 3 Case Đầu vào: log_return vs 4F I(0) vs Close Gốc (C)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    out_png = plots_dir / "ctr_input_ablation_comparison.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {csv_path} & {out_png}")


if __name__ == "__main__":
    main()
