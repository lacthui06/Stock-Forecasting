# -*- coding: utf-8 -*-
"""
Sinh biểu đồ Learning Curves (Train Loss vs Validation Loss theo Epoch 1..20)
cho hai mô hình học sâu LSTM và 1D-CNN trên cổ phiếu CTR.VN (L=5, H in {1, 5, 7}).

Tuân thủ tuyệt đối:
- Dữ liệu: data/raw/CTR.VN.csv (Chronological Split 70/15/15: Train 866 / Val 185).
- Cấu hình huấn luyện đồng nhất với run_pure_h1_experiments.py và run_pure_multistep_experiments.py:
  epochs=20, lr=0.005, batch_size=32, HuberLoss(), Adam, seed=42.
- Đánh giá val_loss trong torch.no_grad() nên không làm thay đổi RNG hay trọng số huấn luyện.
- Xuất:
  1. outputs/published/learning_curves_history.csv
  2. outputs/published/plots/h1_learning_curves.png
  3. outputs/published/plots/multistep_learning_curves.png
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
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster

TICKER = "CTR.VN"
LOOKBACK = 5
EPOCHS = 20
LR = 0.005
BATCH_SIZE = 32
SEED = 42


def make_w(series: np.ndarray, lookback: int, horizon: int):
    X, Y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        Y.append(series[i + lookback : i + lookback + horizon])
    return np.array(X), np.array(Y)


def train_with_history(model: nn.Module, X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.HuberLoss()
    ldr = DataLoader(
        TensorDataset(torch.tensor(X_tr).float(), torch.tensor(Y_tr).float()),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    x_va_t = torch.tensor(X_va).float()
    y_va_t = torch.tensor(Y_va).float()

    train_hist, val_hist = [], []
    for _ in range(EPOCHS):
        model.train()
        batch_losses = []
        for bx, by in ldr:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
            batch_losses.append(float(loss.item()))
        train_epoch_loss = float(np.mean(batch_losses))

        model.eval()
        with torch.no_grad():
            val_loss = float(crit(model(x_va_t), y_va_t).item())

        train_hist.append(train_epoch_loss)
        val_hist.append(val_loss)

    return train_hist, val_hist


def build_datasets_for_horizon(c_vals: np.ndarray, n_tr: int, n_dev: int, horizon: int):
    tr_series = c_vals[:n_tr]
    va_series = c_vals[n_tr - LOOKBACK : n_dev]
    X_tr, Y_tr = make_w(tr_series, LOOKBACK, horizon)
    X_va, Y_va = make_w(va_series, LOOKBACK, horizon)

    X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
    Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
    X_va_ret = np.log(X_va[:, 1:] / X_va[:, :-1])[:, :, np.newaxis]
    Y_va_ret = np.log(Y_va / X_va[:, -1:])
    return X_tr_ret, Y_tr_ret, X_va_ret, Y_va_ret


def plot_panel(ax, epochs_arr, tr_hist, va_hist, title: str):
    best_idx = int(np.argmin(va_hist))
    best_ep = int(epochs_arr[best_idx])
    best_val = float(va_hist[best_idx])

    ax.plot(epochs_arr, tr_hist, label="Train HuberLoss", color="#2563EB", linewidth=2.2, marker="o", markersize=4)
    ax.plot(epochs_arr, va_hist, label="Validation HuberLoss", color="#DC2626", linewidth=2.2, linestyle="--", marker="s", markersize=4)
    ax.scatter([best_ep], [best_val], color="#059669", s=85, zorder=5, label=f"Best Val (Epoch {best_ep}: {best_val:.6f})")
    ax.axvline(best_ep, color="#059669", linestyle=":", alpha=0.75, linewidth=1.4)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("HuberLoss (Log-Return Space)", fontsize=11)
    ax.set_xticks(epochs_arr[::2])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5, loc="upper right")


def main():
    df = pd.read_csv(ROOT_DIR / "data" / "raw" / "CTR.VN.csv", index_col=0)
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    c_vals = df["Close"].values.astype(np.float64)

    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_dev = n_tr + n_va

    rows = []
    curves = {}
    epochs_arr = np.arange(1, EPOCHS + 1)

    for h in (1, 5, 7):
        X_tr_ret, Y_tr_ret, X_va_ret, Y_va_ret = build_datasets_for_horizon(c_vals, n_tr, n_dev, h)
        for mname, model in [
            ("LSTM", LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=h)),
            ("1D-CNN", CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=h)),
        ]:
            tr_h, va_h = train_with_history(model, X_tr_ret, Y_tr_ret, X_va_ret, Y_va_ret)
            curves[(h, mname)] = (tr_h, va_h)
            for ep, tr_v, va_v in zip(epochs_arr, tr_h, va_h):
                rows.append(
                    {
                        "Mã CP": TICKER,
                        "Lookback": f"L={LOOKBACK}",
                        "Horizon": f"H={h}",
                        "Mô Hình": mname,
                        "Epoch": int(ep),
                        "Train HuberLoss": round(tr_v, 6),
                        "Val HuberLoss": round(va_v, 6),
                    }
                )

    pub_dir = ROOT_DIR / "outputs" / "published"
    plots_dir = pub_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df_hist = pd.DataFrame(rows)
    hist_path = pub_dir / "learning_curves_history.csv"
    df_hist.to_csv(hist_path, index=False, encoding="utf-8")

    # 1. H=1 Learning Curves (1x2)
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5), dpi=250)
    plot_panel(axes1[0], epochs_arr, *curves[(1, "LSTM")], "LSTM (H=1, L=5) — Train vs Validation Loss")
    plot_panel(axes1[1], epochs_arr, *curves[(1, "1D-CNN")], "1D-CNN (H=1, L=5) — Train vs Validation Loss")
    fig1.suptitle("CTR.VN (Single-Split 70/15/15) — Đường Cong Học Tập Đơn Bước (H = 1)", fontsize=14, fontweight="bold", y=1.02)
    fig1.tight_layout()
    h1_out = plots_dir / "h1_learning_curves.png"
    fig1.savefig(h1_out, dpi=250, bbox_inches="tight")
    plt.close(fig1)

    # 2. Multi-step H=5 & H=7 Learning Curves (2x2)
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 9), dpi=250)
    plot_panel(axes2[0, 0], epochs_arr, *curves[(5, "LSTM")], "LSTM (H=5, L=5) — Train vs Validation Loss")
    plot_panel(axes2[0, 1], epochs_arr, *curves[(5, "1D-CNN")], "1D-CNN (H=5, L=5) — Train vs Validation Loss")
    plot_panel(axes2[1, 0], epochs_arr, *curves[(7, "LSTM")], "LSTM (H=7, L=5) — Train vs Validation Loss")
    plot_panel(axes2[1, 1], epochs_arr, *curves[(7, "1D-CNN")], "1D-CNN (H=7, L=5) — Train vs Validation Loss")
    fig2.suptitle("CTR.VN (Single-Split 70/15/15) — Đường Cong Học Tập Đa Bước (H = 5 & H = 7)", fontsize=14, fontweight="bold", y=1.01)
    fig2.tight_layout()
    ms_out = plots_dir / "multistep_learning_curves.png"
    fig2.savefig(ms_out, dpi=250, bbox_inches="tight")
    plt.close(fig2)

    print(f"[OK] Saved history CSV: {hist_path}")
    print(f"[OK] Saved H=1 plot: {h1_out}")
    print(f"[OK] Saved Multi-step plot: {ms_out}")

    # Print concise summary for walkthrough verification
    for (h, mname), (tr_h, va_h) in curves.items():
        best_idx = int(np.argmin(va_h))
        print(
            f"  H={h} | {mname:6s} | Ep1 Train={tr_h[0]:.6f} Val={va_h[0]:.6f} | "
            f"Best Val Ep={best_idx + 1} ({va_h[best_idx]:.6f}) | Ep20 Train={tr_h[-1]:.6f} Val={va_h[-1]:.6f}"
        )


if __name__ == "__main__":
    main()
