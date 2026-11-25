"""
Sinh toàn bộ artifacts EDA & Feature Engineering 100% thực tế trên CTR.VN (L=5, 4 đặc trưng rút gọn):
- outputs/published/eda/* (9 biểu đồ chuẩn + eda_summary.json + eda_sliding_window_diagram.png)
- outputs/published/plots/ctr_eda_price_ma20_logreturn.png
- outputs/published/plots/ctr_eda_seasonal_pacf.png
- outputs/published/plots/ctr_feat_correlation_heatmap.png
- outputs/published/plots/ctr_feat_dynamics_4metrics.png
- outputs/published/plots/expanding_folds_timeline.png
- outputs/published/plots/rolling_folds_ziczac_timeline.png
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import pacf

root_dir = Path.cwd().resolve()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.datasets.eda import run_eda
from src.datasets.features import build_quantitative_features
from src.pipeline import run_collection, run_split
from src.utils.config import load_config


def save_sliding_window_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5.2), dpi=180)
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.35, 5.45)
    ax.axis("off")

    ax.set_title(
        "Sơ Đồ Cắt Cửa Sổ Trượt Cố Định L = 5 Phiên (1 Tuần Giao Dịch HOSE) -> H trong {1, 5, 7}",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )

    configs = [
        ("Kịch bản H=1\n(Đơn bước)", 5, 1, 3.85, "#2563eb", "#059669"),
        ("Kịch bản H=5\n(1 tuần)", 5, 5, 2.35, "#2563eb", "#d97706"),
        ("Kịch bản H=7\n(7 phiên)", 5, 7, 0.85, "#2563eb", "#dc2626"),
    ]

    for label, L, H, y0, c_in, c_out in configs:
        ax.text(0.1, y0 + 0.31, label, fontsize=10, fontweight="bold", va="center", color="#0f172a")
        x_start = 2.5
        w = 0.70
        gap = 0.08
        for i in range(L):
            rect = mpatches.FancyBboxPatch(
                (x_start + i * (w + gap), y0),
                w,
                0.60,
                boxstyle="round,pad=0.03",
                facecolor=c_in,
                edgecolor="white",
                alpha=0.88,
            )
            ax.add_patch(rect)
            ax.text(
                x_start + i * (w + gap) + w / 2,
                y0 + 0.30,
                f"t-{L-1-i}" if i < L - 1 else "t",
                color="white",
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="center",
            )
        x_arr = x_start + L * (w + gap) + 0.05
        ax.annotate(
            "",
            xy=(x_arr + 0.45, y0 + 0.30),
            xytext=(x_arr, y0 + 0.30),
            arrowprops=dict(arrowstyle="->", lw=2, color="#475569"),
        )
        x_out = x_arr + 0.55
        for j in range(H):
            rect = mpatches.FancyBboxPatch(
                (x_out + j * (w + gap), y0),
                w,
                0.60,
                boxstyle="round,pad=0.03",
                facecolor=c_out,
                edgecolor="white",
                alpha=0.90,
            )
            ax.add_patch(rect)
            ax.text(
                x_out + j * (w + gap) + w / 2,
                y0 + 0.30,
                f"t+{j+1}",
                color="white",
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="center",
            )

    in_patch = mpatches.Patch(color="#2563eb", label="Lookback L=5 phiên (DL: chuỗi Log-Return I(0) | LR/ARIMA: Close VND)")
    h1_patch = mpatches.Patch(color="#059669", label="Chân trời H=1 (03_modeling.ipynb)")
    h5_patch = mpatches.Patch(color="#d97706", label="Chân trời H=5 (04_multi_step_extension.ipynb)")
    h7_patch = mpatches.Patch(color="#dc2626", label="Chân trời H=7 (04_multi_step_extension.ipynb)")
    ax.legend(handles=[in_patch, h1_patch, h5_patch, h7_patch], loc="lower center", ncol=2, frameon=True, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_ctr_eda_overview(df: pd.DataFrame, manifest, out_dir: Path) -> None:
    close = df["Close"]
    ma20 = close.rolling(20).mean()
    log_ret = np.log(close / close.shift(1)).dropna()
    t_end = manifest.train_count
    v_end = t_end + manifest.val_count

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})
    plt.subplots_adjust(hspace=0.18, top=0.90)

    ax1.axvspan(df.index[0], df.index[t_end - 1], color="#2563eb", alpha=0.07, label=f"Train 70% ({manifest.train_count} phiên)")
    ax1.axvspan(df.index[t_end], df.index[v_end - 1], color="#f59e0b", alpha=0.09, label=f"Validation 15% ({manifest.val_count} phiên)")
    ax1.axvspan(df.index[v_end], df.index[-1], color="#10b981", alpha=0.09, label=f"Holdout Test 15% ({manifest.test_count} phiên)")

    ax1.plot(df.index, close, color="#0f172a", lw=1.6, label="CTR.VN Close (VND)")
    ax1.plot(df.index, ma20, color="#ef4444", lw=1.4, linestyle="--", label="Đường MA-20")
    ax1.axvline(df.index[t_end], color="#b45309", linestyle=":", lw=1.3)
    ax1.axvline(df.index[v_end], color="#047857", linestyle=":", lw=1.3)
    ax1.set_title("CTR.VN (Viettel Construction - Sàn HOSE): Giá Đóng Cửa, MA20 & Phân Vùng Thời Gian", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Giá Đóng Cửa (VND)", fontsize=10.5)
    ax1.legend(loc="upper left", ncol=3, fontsize=9, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(log_ret.index, log_ret.values, color="#1d4ed8", lw=0.9, label="Log Return r_t hàng ngày")
    ax2.axhline(0, color="#334155", lw=0.9, linestyle="--")
    ax2.axhline(0.07, color="#dc2626", lw=1.0, linestyle=":", label="Biên độ trần/sàn HOSE (+-7%)")
    ax2.axhline(-0.07, color="#dc2626", lw=1.0, linestyle=":")
    ax2.set_title(f"Chuỗi Tỷ Suất Sinh Lời Log Return Dừng I(0) (Std = {log_ret.std():.4f})", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Log Return", fontsize=10.5)
    ax2.set_xlabel("Ngày Giao Dịch", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.savefig(out_dir / "ctr_eda_price_ma20_logreturn.png", dpi=200, bbox_inches="tight")
    plt.close()

    train_close = close.iloc[:t_end]
    train_ret = np.log(train_close / train_close.shift(1)).dropna()
    decomp = seasonal_decompose(train_close, model="additive", period=5, extrapolate_trend="period")
    pacf_vals = pacf(train_ret, nlags=15, method="ywm")
    ci = 1.96 / np.sqrt(len(train_ret))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.4))
    plt.subplots_adjust(hspace=0.38, top=0.91)

    ax1.plot(decomp.seasonal.index[-120:], decomp.seasonal.iloc[-120:], color="#2563eb", lw=1.8, marker="o", markersize=3)
    ax1.axhline(0, color="#64748b", linestyle="--", lw=1.0)
    ax1.set_title("CTR.VN — Thành Phần Mùa Vụ Tuần 5 Phiên (120 Phiên Train Cuối, Period = 5)", fontsize=12.5, fontweight="bold")
    ax1.set_ylabel("Biên Độ Seasonal (VND)", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    lags = np.arange(len(pacf_vals))
    ax2.bar(lags, pacf_vals, width=0.35, color="#059669", alpha=0.85, label="PACF(Log Return)")
    ax2.axhspan(-ci, ci, color="#94a3b8", alpha=0.25, label="Vùng Tin Cậy 95%")
    ax2.axvline(5.5, color="#dc2626", linestyle="--", lw=1.8, label="Ngưỡng Cố Định Lookback L = 5")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(lags)
    ax2.set_title("CTR.VN — Tự Tương Quan Riêng Phần (PACF) Của Log Return Trên Tập Train", fontsize=12.5, fontweight="bold")
    ax2.set_xlabel("Độ Trễ Lag (Phiên)", fontsize=10.5)
    ax2.set_ylabel("PACF", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.savefig(out_dir / "ctr_eda_seasonal_pacf.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_feature_plots(df: pd.DataFrame, manifest, out_dir: Path) -> None:
    plt.rcParams["figure.autolayout"] = False
    train_df = df.iloc[:manifest.train_count]
    feat_full = build_quantitative_features(train_df, reduced=False)
    feat_red = build_quantitative_features(train_df, reduced=True)

    fig = plt.figure(figsize=(17.0, 6.4), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.05, 0.055], wspace=0.45, left=0.10, right=0.92, top=0.80, bottom=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    fig.suptitle("CTR.VN — Kiểm Toán Đa Cộng Tuyến & Rút Gọn Còn 4 Đặc Trưng Trực Giao Dừng I(0)", fontsize=13.5, fontweight="bold", y=0.95)

    for ax, fdf, title in [
        (ax1, feat_full, "Trước Rút Gọn: 6 Đặc Trưng\n(intraday_body ~ log_return, rsi ~ trend_dist)"),
        (ax2, feat_red, "Sau Rút Gọn (Hiện Hành): 4 Đặc Trưng Tối Giản\n(Độc Lập Thông Tin, Giảm Dư Thừa)"),
    ]:
        corr = fdf.corr()
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        cols = list(corr.columns)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=28, ha="right", fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(cols)))
        ax.set_yticklabels(cols, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        for r in range(len(cols)):
            for c in range(len(cols)):
                v = corr.values[r, c]
                txt_col = "white" if abs(v) > 0.65 else "#0f172a"
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=9, fontweight="bold", color=txt_col)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Hệ Số Tương Quan Pearson r", fontsize=10, fontweight="bold")
    plt.savefig(out_dir / "ctr_feat_correlation_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()

    feat_all = build_quantitative_features(df, reduced=True)
    t_end = manifest.train_count
    v_end = t_end + manifest.val_count

    specs = [
        ("log_return", "1. log_return = ln(Close_t / Close_{t-1})", "#1d4ed8"),
        ("intraday_spread", "2. intraday_spread = (High - Low) / Close", "#d97706"),
        ("volume_ratio", "3. volume_ratio = ln(Vol / MA20(Vol))", "#059669"),
        ("trend_dist_ma20", "4. trend_dist_ma20 = (Close - MA20) / MA20", "#7c3aed"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(14, 11.4), sharex=True)
    plt.subplots_adjust(hspace=0.35, top=0.92)
    fig.suptitle("CTR.VN — Động Lực Thời Gian Của 4 Đặc Trưng Rút Gọn Dừng I(0) (L=5)", fontsize=14, fontweight="bold", y=0.97)

    for idx, (col, label, color) in enumerate(specs):
        ax = axes[idx]
        ax.plot(feat_all.index, feat_all[col], color=color, lw=1.0)
        ax.axhline(0, color="#64748b", linestyle="--", lw=0.8)
        ax.axvline(df.index[t_end], color="#b45309", linestyle=":", lw=1.4, label="Ranh giới Train/Val" if idx == 0 else "")
        ax.axvline(df.index[v_end], color="#047857", linestyle=":", lw=1.4, label="Ranh giới Val/Test" if idx == 0 else "")
        ax.set_title(label, fontsize=11, fontweight="bold", loc="left")
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Ngày Giao Dịch CTR.VN (2022-02-23 -> 2026-11-20)", fontsize=10.5)

    plt.savefig(out_dir / "ctr_feat_dynamics_4metrics.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_cv_timelines(n: int, n_dev: int, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 4.9), dpi=180)
    stages_exp = [
        ("Holdout Test (Sealed)", [(0, n_dev, "#3b82f6", f"Train Dev (0..{n_dev})"), (n_dev, n, "#dc2626", f"Pure Holdout ({n_dev}..{n})")]),
        ("Fold 3", [(0, 900, "#3b82f6", "Train (0..900)"), (900, n_dev, "#f59e0b", f"Val (900..{n_dev})")]),
        ("Fold 2", [(0, 750, "#3b82f6", "Train (0..750)"), (750, 900, "#f59e0b", "Val (750..900)")]),
        ("Fold 1", [(0, 600, "#3b82f6", "Train (0..600)"), (600, 750, "#f59e0b", "Val (600..750)")]),
    ]
    for y_idx, (row_lbl, segs) in enumerate(stages_exp):
        for start, end, col, txt in segs:
            ax.barh(y_idx, end - start, left=start, height=0.55, color=col, alpha=0.88, edgecolor="white")
            ax.text((start + end) / 2, y_idx, txt, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.axvline(n_dev, color="#991b1b", linestyle="--", lw=1.8)
    ax.set_yticks(range(len(stages_exp)))
    ax.set_yticklabels([s[0] for s in stages_exp], fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, n + 20)
    ax.set_xlabel(f"Chỉ Số Phiên Giao Dịch CTR.VN (Tổng {n} phiên | Development = {n_dev} | Holdout Test = {n - n_dev})", fontsize=10.5, fontweight="bold")
    ax.set_title("Case Split 2: Cửa Sổ Mở Rộng Lũy Tiến (Expanding Window CV — Branch main, CTR.VN, L=5)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.savefig(out_dir / "expanding_folds_timeline.png", dpi=200, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(14, 4.9), dpi=180)
    roll_start_hold = n_dev - 600
    stages_roll = [
        ("Holdout Test (Sealed)", [(0, roll_start_hold, "#cbd5e1", "Bỏ cũ"), (roll_start_hold, n_dev, "#3b82f6", f"Fixed 600 ({roll_start_hold}..{n_dev})"), (n_dev, n, "#dc2626", f"Holdout ({n_dev}..{n})")]),
        ("Fold 3", [(0, 300, "#cbd5e1", "Bỏ cũ"), (300, 900, "#3b82f6", "Fixed 600 (300..900)"), (900, n_dev, "#f59e0b", f"Val (900..{n_dev})")]),
        ("Fold 2", [(0, 150, "#cbd5e1", "Bỏ cũ"), (150, 750, "#3b82f6", "Fixed 600 (150..750)"), (750, 900, "#f59e0b", "Val (750..900)")]),
        ("Fold 1", [(0, 600, "#3b82f6", "Fixed 600 (0..600)"), (600, 750, "#f59e0b", "Val (600..750)")]),
    ]
    for y_idx, (row_lbl, segs) in enumerate(stages_roll):
        for start, end, col, txt in segs:
            ax.barh(y_idx, end - start, left=start, height=0.55, color=col, alpha=0.90, edgecolor="white")
            tcol = "#475569" if col == "#cbd5e1" else "white"
            if end - start >= 120:
                ax.text((start + end) / 2, y_idx, txt, ha="center", va="center", color=tcol, fontsize=9, fontweight="bold")
    ax.axvline(n_dev, color="#991b1b", linestyle="--", lw=1.8)
    ax.set_yticks(range(len(stages_roll)))
    ax.set_yticklabels([s[0] for s in stages_roll], fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, n + 20)
    ax.set_xlabel(f"Chỉ Số Phiên Giao Dịch CTR.VN (Cửa sổ cố định 600 phiên | Holdout Test = {n - n_dev} phiên)", fontsize=10.5, fontweight="bold")
    ax.set_title("Case Split 3: Cửa Sổ Cuộn Cố Định Ziczac (Fixed Rolling Window CV — Branch rolling, CTR.VN, L=5)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.savefig(out_dir / "rolling_folds_ziczac_timeline.png", dpi=200, bbox_inches="tight")
    plt.close()


def load_ctr_local_csv() -> pd.DataFrame:
    df = pd.read_csv(root_dir / "data" / "raw" / "CTR.VN.csv", index_col=0)
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def main() -> None:
    cfg = load_config("config/default_config.yaml")
    df = load_ctr_local_csv()
    manifest = run_split(cfg, df)

    eda_dir = Path("outputs/published/eda")
    plots_dir = Path("outputs/published/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Generating core EDA on {cfg.data.ticker} ({len(df)} rows) -> {eda_dir}")
    run_eda(df, manifest, output_dir=eda_dir, target_col=cfg.data.target_col, ticker=cfg.data.ticker, currency="VND")
    save_sliding_window_diagram(eda_dir / "eda_sliding_window_diagram.png")

    print("[2/4] Generating CTR.VN EDA overview & seasonal PACF plots...")
    save_ctr_eda_overview(df, manifest, plots_dir)

    print("[3/4] Generating CTR.VN 4-feature correlation & dynamics plots...")
    save_feature_plots(df, manifest, plots_dir)

    print("[4/4] Generating Expanding & Rolling CV timeline diagrams for CTR.VN...")
    n = len(df)
    n_dev = int(n * 0.70) + int(n * 0.15)
    save_cv_timelines(n, n_dev, plots_dir)
    print("Done regenerating all CTR.VN EDA & Feature Engineering artifacts!")


if __name__ == "__main__":
    main()
