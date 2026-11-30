# -*- coding: utf-8 -*-
"""
Sinh biểu đồ Learning Curves (Train Loss vs Validation Loss theo Epoch 1..20)
cho hai mô hình học sâu LSTM và 1D-CNN trên cổ phiếu CTR.VN (L=5, H in {1, 5, 7}),
so sánh trực tiếp 2 nhánh Split Walk-Forward CV tại Fold 3 (cùng Val 900..1051):
- Expanding Window CV (branch main): Train 0..900 (900 phiên) -> Val 900..1051 (151 phiên)
- Fixed Rolling Window CV (branch rolling): Train 300..900 (600 phiên) -> Val 900..1051 (151 phiên)

Tuân thủ tuyệt đối cấu hình TH1 Cold Start trong run_pure_h1_experiments.py & generate_multistep_heatmaps.py:
  epochs=20, lr=0.005, batch_size=32, HuberLoss(), Adam, seed=42.

Xuất:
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


def build_datasets_for_fold(c_vals: np.ndarray, s_tr: int, e_tr: int, s_ev: int, e_ev: int, horizon: int):
    tr_series = c_vals[s_tr:e_tr]
    va_series = c_vals[s_ev - LOOKBACK : e_ev]
    X_tr, Y_tr = make_w(tr_series, LOOKBACK, horizon)
    X_va, Y_va = make_w(va_series, LOOKBACK, horizon)

    X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
    Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
    X_va_ret = np.log(X_va[:, 1:] / X_va[:, :-1])[:, :, np.newaxis]
    Y_va_ret = np.log(Y_va / X_va[:, -1:])
    return X_tr_ret, Y_tr_ret, X_va_ret, Y_va_ret


def plot_panel(
    ax,
    epochs_arr,
    tr_hist,
    va_hist,
    title: str,
    *,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    title_size: float = 11.5,
    legend_size: float = 9.0,
):
    best_idx = int(np.argmin(va_hist))
    best_ep = int(epochs_arr[best_idx])
    best_val = float(va_hist[best_idx])

    ax.plot(epochs_arr, tr_hist, label="Train HuberLoss", color="#2563EB", linewidth=2.1, marker="o", markersize=3.8)
    ax.plot(epochs_arr, va_hist, label="Val HuberLoss", color="#DC2626", linewidth=2.1, linestyle="--", marker="s", markersize=3.8)
    ax.scatter([best_ep], [best_val], color="#059669", s=75, zorder=5, label=f"Best Val (Ep {best_ep}: {best_val:.6f})")
    ax.axvline(best_ep, color="#059669", linestyle=":", alpha=0.75, linewidth=1.3)

    ax.set_title(title, fontsize=title_size, fontweight="bold", pad=8)
    if show_xlabel:
        ax.set_xlabel("Epoch", fontsize=10.5)
    if show_ylabel:
        ax.set_ylabel("HuberLoss (Log-Return)", fontsize=10.5)
    ax.set_xticks(epochs_arr[::2])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=legend_size, loc="upper right")


def main():
    df = pd.read_csv(ROOT_DIR / "data" / "raw" / "CTR.VN.csv", index_col=0)
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    c_vals = df["Close"].values.astype(np.float64)

    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_dev = n_tr + n_va

    # Fold 3 của cả 2 nhánh CV dùng chung tập Validation [900..1051] để đối chiếu trực tiếp
    split_specs = [
        ("Expanding CV (main)", "Expanding (0..900)", 0, 900, 900, n_dev),
        ("Rolling CV (rolling)", "Rolling (300..900)", 300, 900, 900, n_dev),
    ]

    rows = []
    curves = {}
    epochs_arr = np.arange(1, EPOCHS + 1)

    for split_key, _, s_tr, e_tr, s_ev, e_ev in split_specs:
        for h in (1, 5, 7):
            X_tr_ret, Y_tr_ret, X_va_ret, Y_va_ret = build_datasets_for_fold(c_vals, s_tr, e_tr, s_ev, e_ev, h)
            for mname, model in [
                ("LSTM", LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=h)),
                ("1D-CNN", CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=h)),
            ]:
                tr_h, va_h = train_with_history(model, X_tr_ret, Y_tr_ret, X_va_ret, Y_va_ret)
                curves[(split_key, h, mname)] = (tr_h, va_h)
                for ep, tr_v, va_v in zip(epochs_arr, tr_h, va_h):
                    rows.append(
                        {
                            "Mã CP": TICKER,
                            "Nhánh CV": split_key,
                            "Fold": "Fold 3",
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

    # 1. H=1 Learning Curves (2x2: Row 0 = Expanding CV, Row 1 = Fixed Rolling CV)
    fig1, axes1 = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=220)
    for r_idx, (split_key, split_short, _, _, _, _) in enumerate(split_specs):
        for c_idx, mname in enumerate(("LSTM", "1D-CNN")):
            plot_panel(
                axes1[r_idx, c_idx],
                epochs_arr,
                *curves[(split_key, 1, mname)],
                f"{split_short} — {mname} (H=1, L=5)",
                show_xlabel=(r_idx == 1),
                show_ylabel=(c_idx == 0),
                title_size=11.8,
                legend_size=9.2,
            )
    fig1.suptitle(
        "CTR.VN (Expanding CV vs Fixed Rolling CV · Fold 3, Val 900..1051) — Learning Curves Đơn Bước (H = 1)",
        fontsize=13.8,
        fontweight="bold",
        y=0.98,
    )
    fig1.tight_layout(rect=[0, 0, 1, 0.95])
    h1_out = plots_dir / "h1_learning_curves.png"
    fig1.savefig(h1_out, dpi=220, bbox_inches="tight")
    plt.close(fig1)

    # 2. Multi-step H=5 & H=7 Learning Curves (2x4: Row 0 = H=5, Row 1 = H=7 | Cols 0..1 Expanding, Cols 2..3 Rolling)
    fig2, axes2 = plt.subplots(2, 4, figsize=(21, 9.4), dpi=200)
    col_specs = [
        ("Expanding CV (main)", "Expanding (0..900)", "LSTM"),
        ("Expanding CV (main)", "Expanding (0..900)", "1D-CNN"),
        ("Rolling CV (rolling)", "Rolling (300..900)", "LSTM"),
        ("Rolling CV (rolling)", "Rolling (300..900)", "1D-CNN"),
    ]
    for r_idx, h_val in enumerate((5, 7)):
        for c_idx, (split_key, split_short, mname) in enumerate(col_specs):
            plot_panel(
                axes2[r_idx, c_idx],
                epochs_arr,
                *curves[(split_key, h_val, mname)],
                f"{split_short} · {mname} (H={h_val})",
                show_xlabel=(r_idx == 1),
                show_ylabel=(c_idx == 0),
                title_size=10.8,
                legend_size=8.3,
            )
    fig2.suptitle(
        "CTR.VN (Expanding CV vs Fixed Rolling CV · Fold 3, Val 900..1051) — Learning Curves Đa Bước (H = 5 & H = 7)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    ms_out = plots_dir / "multistep_learning_curves.png"
    fig2.savefig(ms_out, dpi=200, bbox_inches="tight")
    plt.close(fig2)

    print(f"[OK] Saved history CSV: {hist_path}")
    print(f"[OK] Saved H=1 plot: {h1_out}")
    print(f"[OK] Saved Multi-step plot: {ms_out}")

    for (split_key, h, mname), (tr_h, va_h) in curves.items():
        best_idx = int(np.argmin(va_h))
        print(
            f"  {split_key:22s} | H={h} | {mname:6s} | Ep1 Train={tr_h[0]:.6f} Val={va_h[0]:.6f} | "
            f"Best Val Ep={best_idx + 1} ({va_h[best_idx]:.6f}) | Ep20 Train={tr_h[-1]:.6f} Val={va_h[-1]:.6f}"
        )


if __name__ == "__main__":
    main()
