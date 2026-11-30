"""
Thực nghiệm thuần túy Đa bước (STRICTLY L=5, H=5 và H=7) trên cổ phiếu CTR.VN (VND).
Chỉ gồm 4 mô hình hiện hành: Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN.

Sinh ra:
- outputs/published/multistep_h5_h7_results.csv (8 lượt: L=5 x H in {5, 7} x 4 models)
- outputs/published/multistep_step_by_step_metrics.csv (Step 1 -> Step 7 error progression)
- Lưu checkpoint thật H=5 & H=7 cho Single-Split, Expanding (0..1051), Rolling (451..1051)
  vào outputs/published/models/ và cập nhật registry.json.
- 4 biểu đồ sạch 0 đè chữ:
  1. outputs/published/plots/multistep_h5_vs_h7_trajectories.png
  2. outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png
  3. outputs/published/plots/multistep_error_progression_by_step.png
  4. outputs/published/plots/multistep_scatter_actual_vs_predicted.png
"""

import hashlib
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

root_dir = Path.cwd().resolve()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.models.baselines import LinearRegressionBaseline, ArimaBaseline
from src.models.lstm import LSTMForecaster
from src.models.cnn import CNN1DForecaster
from src.evaluation.metrics import calculate_metrics

TICKER = "CTR.VN"
UNIT = "VND"
L = 5
HORIZONS = [5, 7]
MODELS_LIST = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reuse_identical_artifact(path: Path, canonical_path: Path) -> Path:
    """Reuse an identical fitted ARIMA object across horizons without losing registry entries."""
    if path != canonical_path and canonical_path.is_file():
        if sha256_file(path) == sha256_file(canonical_path):
            path.unlink()
            return canonical_path
    return path


def make_w(series: np.ndarray, lookback: int, horizon: int):
    X, Y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        Y.append(series[i + lookback : i + lookback + horizon])
    return np.array(X), np.array(Y)


def train_torch_model(model, X_tr, Y_tr, epochs=20, lr=0.005, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.HuberLoss()
    ldr = DataLoader(
        TensorDataset(torch.tensor(X_tr).float(), torch.tensor(Y_tr).float()),
        batch_size=32,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for bx, by in ldr:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
    model.eval()
    return model


def save_multistep_bundle(strategy_key: str, horizon: int, lr_mod, tr_m: float, tr_s: float, arima_mod, lstm_mod, cnn_mod, metrics_map: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {}

    lr_path = out_dir / f"{strategy_key}_h{horizon}_linear_regression.json"
    lr_path.write_text(
        json.dumps(
            {
                "model_type": "LinearRegressionBaseline",
                "ticker": TICKER,
                "lookback": L,
                "horizon": horizon,
                "tr_mean": float(tr_m),
                "tr_std": float(tr_s),
                "coef": lr_mod.model.coef_.tolist(),
                "intercept": lr_mod.model.intercept_.tolist(),
                "metrics": metrics_map.get("Linear Regression", {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    bundle["Linear Regression"] = {"path": str(lr_path.as_posix()), "sha256": sha256_file(lr_path)}

    ar_path = out_dir / f"{strategy_key}_h{horizon}_arima.pkl"
    arima_mod.results.save(str(ar_path))
    if horizon == 7:
        ar_path = reuse_identical_artifact(
            ar_path,
            out_dir / f"{strategy_key}_h5_arima.pkl",
        )
    bundle["ARIMA(5,1,0)"] = {
        "path": str(ar_path.as_posix()),
        "order": list(arima_mod.order),
        "sha256": sha256_file(ar_path),
        "metrics": metrics_map.get("ARIMA(5,1,0)", {}),
    }

    lstm_path = out_dir / f"{strategy_key}_h{horizon}_lstm.pt"
    torch.save(
        {
            "model_state_dict": lstm_mod.state_dict(),
            "arch": {"input_dim": 1, "hidden_dim": 32, "num_layers": 2, "dropout": 0.1, "horizon": horizon, "lookback": L},
            "metrics": metrics_map.get("LSTM", {}),
        },
        lstm_path,
    )
    bundle["LSTM"] = {"path": str(lstm_path.as_posix()), "sha256": sha256_file(lstm_path)}

    cnn_path = out_dir / f"{strategy_key}_h{horizon}_cnn.pt"
    torch.save(
        {
            "model_state_dict": cnn_mod.state_dict(),
            "arch": {"input_dim": 1, "channels": 32, "kernel_size": 3, "dropout": 0.1, "horizon": horizon, "lookback": L},
            "metrics": metrics_map.get("1D-CNN", {}),
        },
        cnn_path,
    )
    bundle["1D-CNN"] = {"path": str(cnn_path.as_posix()), "sha256": sha256_file(cnn_path)}

    return bundle


def fit_and_eval_strategy(c_vals, s_tr, e_tr, n_dev, n_total, horizon):
    tr_series = c_vals[s_tr:e_tr]
    ev_series = c_vals[n_dev - L : n_total]
    X_tr, Y_tr = make_w(tr_series, L, horizon)
    X_te, Y_te = make_w(ev_series, L, horizon)

    y_real_flat = Y_te.ravel()
    y_orig_flat = np.repeat(X_te[:, -1], horizon)

    tr_m, tr_s = float(X_tr.mean()), float(X_tr.std() + 1e-8)
    lr = LinearRegressionBaseline(lookback=L, horizon=horizon)
    lr.fit((X_tr - tr_m) / tr_s, (Y_tr - tr_m) / tr_s)
    pred_lr = lr.predict((X_te - tr_m) / tr_s) * tr_s + tr_m
    m_lr = calculate_metrics(y_real_flat, pred_lr.ravel(), y_orig_flat)

    arima = ArimaBaseline(order=(5, 1, 0), horizon=horizon).fit(tr_series)
    pred_arima = arima.predict_rolling(c_vals, fit_end_idx=e_tr, eval_start_idx=n_dev, eval_end_idx=n_total, horizon=horizon)[:, :horizon]
    m_ar = calculate_metrics(y_real_flat, pred_arima.ravel(), y_orig_flat)

    X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
    Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
    X_te_ret = np.log(X_te[:, 1:] / X_te[:, :-1])[:, :, np.newaxis]

    lstm = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=horizon)
    lstm = train_torch_model(lstm, X_tr_ret, Y_tr_ret, epochs=20, lr=0.005, seed=42)
    with torch.no_grad():
        p_ret_lstm = lstm(torch.tensor(X_te_ret).float()).numpy()
    pred_lstm = X_te[:, -1:] * np.exp(p_ret_lstm)
    m_lstm = calculate_metrics(y_real_flat, pred_lstm.ravel(), y_orig_flat)

    cnn = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=horizon)
    cnn = train_torch_model(cnn, X_tr_ret, Y_tr_ret, epochs=20, lr=0.005, seed=42)
    with torch.no_grad():
        p_ret_cnn = cnn(torch.tensor(X_te_ret).float()).numpy()
    pred_cnn = X_te[:, -1:] * np.exp(p_ret_cnn)
    m_cnn = calculate_metrics(y_real_flat, pred_cnn.ravel(), y_orig_flat)

    return {
        "Y_te": Y_te,
        "y_real_flat": y_real_flat,
        "pred_lr": pred_lr,
        "pred_arima": pred_arima,
        "pred_lstm": pred_lstm,
        "pred_cnn": pred_cnn,
        "metrics": {
            "Linear Regression": m_lr,
            "ARIMA(5,1,0)": m_ar,
            "LSTM": m_lstm,
            "1D-CNN": m_cnn,
        },
        "models": (lr, tr_m, tr_s, arima, lstm, cnn),
    }


def main() -> None:
    df = pd.read_csv(f"data/raw/{TICKER}.csv", index_col=0, parse_dates=True).dropna()
    c_vals = df["Close"].values
    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_dev = n_tr + n_va

    models_out = Path("outputs/published/models")
    plots_dir = Path("outputs/published/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    reg_path = models_out / "registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}

    all_ms_results = []
    step_progression_results = []
    trajectories_data = {}
    scatter_data = {}

    for H_val in HORIZONS:
        print(f"Running Single-Split 70/15/15 for {TICKER} (L={L}, H={H_val})...")
        res = fit_and_eval_strategy(c_vals, 0, n_tr, n_dev, n, H_val)
        metrics_map = {}
        for mname in MODELS_LIST:
            met = res["metrics"][mname]
            row = {
                "Mã CP": TICKER, "Lookback": f"L={L}", "Horizon": f"H={H_val}", "Mô Hình": mname,
                "RMSE": round(met.rmse, 3), "MAE": round(met.mae, 3), "MAPE (%)": round(met.mape, 2),
                "R2": round(met.r2, 3), "DA (%)": round(met.directional_accuracy, 2),
            }
            all_ms_results.append(row)
            metrics_map[mname] = row

        trajectories_data[H_val] = res
        scatter_data[H_val] = {
            "y_real": res["y_real_flat"],
            "Linear Regression": res["pred_lr"].ravel(),
            "ARIMA(5,1,0)": res["pred_arima"].ravel(),
            "LSTM": res["pred_lstm"].ravel(),
            "1D-CNN": res["pred_cnn"].ravel(),
        }

        if H_val == 7:
            Y_te = res["Y_te"]
            for h_step in range(1, 8):
                step_progression_results.append({
                    "Mã CP": TICKER, "Step": f"h={h_step}",
                    "MAE_LR": round(float(np.mean(np.abs(Y_te[:, h_step - 1] - res["pred_lr"][:, h_step - 1]))), 3),
                    "MAE_ARIMA": round(float(np.mean(np.abs(Y_te[:, h_step - 1] - res["pred_arima"][:, h_step - 1]))), 3),
                    "MAE_LSTM": round(float(np.mean(np.abs(Y_te[:, h_step - 1] - res["pred_lstm"][:, h_step - 1]))), 3),
                    "MAE_CNN": round(float(np.mean(np.abs(Y_te[:, h_step - 1] - res["pred_cnn"][:, h_step - 1]))), 3),
                })

        lr_m, tr_m, tr_s, arima_m, lstm_m, cnn_m = res["models"]
        registry[f"single_split_h{H_val}"] = save_multistep_bundle(
            "single_split", H_val, lr_m, tr_m, tr_s, arima_m, lstm_m, cnn_m, metrics_map, models_out
        )

        # Also train & save Expanding & Rolling Holdout variants for Streamlit UI completeness
        res_exp = fit_and_eval_strategy(c_vals, 0, n_dev, n_dev, n, H_val)
        lr_e, tr_me, tr_se, ar_e, ls_e, cn_e = res_exp["models"]
        registry[f"expanding_th1_h{H_val}"] = save_multistep_bundle(
            "expanding_th1", H_val, lr_e, tr_me, tr_se, ar_e, ls_e, cn_e,
            {k: {"RMSE": round(v.rmse, 3), "MAE": round(v.mae, 3), "R2": round(v.r2, 3), "DA (%)": round(v.directional_accuracy, 2)} for k, v in res_exp["metrics"].items()},
            models_out,
        )

        res_roll = fit_and_eval_strategy(c_vals, n_dev - 600, n_dev, n_dev, n, H_val)
        lr_r, tr_mr, tr_sr, ar_r, ls_r, cn_r = res_roll["models"]
        registry[f"rolling_th1_h{H_val}"] = save_multistep_bundle(
            "rolling_th1", H_val, lr_r, tr_mr, tr_sr, ar_r, ls_r, cn_r,
            {k: {"RMSE": round(v.rmse, 3), "MAE": round(v.mae, 3), "R2": round(v.r2, 3), "DA (%)": round(v.directional_accuracy, 2)} for k, v in res_roll["metrics"].items()},
            models_out,
        )

    reg_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")

    df_ms = pd.DataFrame(all_ms_results)
    df_ms.to_csv("outputs/published/multistep_h5_h7_results.csv", index=False)
    df_steps = pd.DataFrame(step_progression_results)
    df_steps.to_csv("outputs/published/multistep_step_by_step_metrics.csv", index=False)
    print(df_ms.to_string(index=False))

    # ==========================================
    # PLOTS FOR CTR.VN (L=5, H=5 & H=7)
    # ==========================================
    colors = {"Actual": "#0f172a", "Linear Regression": "#2563eb", "ARIMA(5,1,0)": "#16a34a", "LSTM": "#f59e0b", "1D-CNN": "#dc2626"}

    # PLOT 1: 1x2 Grid H=5 vs H=7 Trajectories (CTR.VN)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), dpi=180)
    plt.subplots_adjust(wspace=0.20, top=0.78, bottom=0.14)
    fig.suptitle("CTR.VN (L=5) — Quỹ Đạo Dự Báo Đa Bước (Bước Cuối t+H): H=5 (Trái) vs H=7 (Phải)", fontsize=14.5, fontweight="bold", y=0.96)

    for c_idx, H_val in enumerate(HORIZONS):
        ax = axes[c_idx]
        d = trajectories_data[H_val]
        y_r = d["Y_te"][:, -1][-100:]
        x_ax = np.arange(len(y_r))
        ax.plot(x_ax, y_r, color=colors["Actual"], lw=2.2, label="Giá Thực Tế" if c_idx == 0 else "")
        ax.plot(x_ax, d["pred_lr"][:, -1][-100:], color=colors["Linear Regression"], linestyle="--", alpha=0.85, label="Linear Regression" if c_idx == 0 else "")
        ax.plot(x_ax, d["pred_arima"][:, -1][-100:], color=colors["ARIMA(5,1,0)"], linestyle="-.", alpha=0.85, label="ARIMA(5,1,0)" if c_idx == 0 else "")
        ax.plot(x_ax, d["pred_lstm"][:, -1][-100:], color=colors["LSTM"], linestyle=":", lw=2.1, alpha=0.95, label="LSTM" if c_idx == 0 else "")
        ax.plot(x_ax, d["pred_cnn"][:, -1][-100:], color=colors["1D-CNN"], linestyle="-", lw=1.5, alpha=0.82, label="1D-CNN" if c_idx == 0 else "")
        ax.set_title(f"Chân Trời H={H_val} (Điểm Đích t+{H_val})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Phiên Giao Dịch (100 Phiên Holdout Test Cuối)", fontsize=10)
        ax.set_ylabel("Giá Đóng Cửa (VND)" if c_idx == 0 else "", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=5, fontsize=9.5, frameon=True)
    plt.savefig(plots_dir / "multistep_h5_vs_h7_trajectories.png", dpi=200, bbox_inches="tight")
    plt.close()

    # PLOT 2: R2 Decay H=5 vs H=7 (CTR.VN)
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=180)
    r2_h5 = [float(df_ms[(df_ms["Horizon"] == "H=5") & (df_ms["Mô Hình"] == m)]["R2"].values[0]) for m in MODELS_LIST]
    r2_h7 = [float(df_ms[(df_ms["Horizon"] == "H=7") & (df_ms["Mô Hình"] == m)]["R2"].values[0]) for m in MODELS_LIST]
    x = np.arange(len(MODELS_LIST))
    w = 0.34
    b1 = ax.bar(x - w / 2, r2_h5, w, label="Horizon H=5 (1 tuần giao dịch)", color="#2563eb", alpha=0.88)
    b2 = ax.bar(x + w / 2, r2_h7, w, label="Horizon H=7 (7 phiên kế tiếp)", color="#ea580c", alpha=0.88)
    for b in list(b1) + list(b2):
        h_v = b.get_height()
        ax.annotate(f"{h_v:.3f}", (b.get_x() + b.get_width() / 2, max(0.0, h_v)), ha="center", va="bottom", fontsize=9.5, fontweight="bold", xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0.0, max(1.0, max(r2_h5 + r2_h7) + 0.12))
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS_LIST, fontsize=11, fontweight="bold")
    ax.set_ylabel("Hệ Số Xác Định R²", fontsize=10.5)
    ax.set_title("CTR.VN (L=5) — Suy Giảm Hệ Số R² Khi Kéo Dài Chân Trời H=5 sang H=7", fontsize=13.5, fontweight="bold", pad=14)
    ax.legend(loc="upper right", fontsize=10, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")
    plt.savefig(plots_dir / "multistep_r2_h5_vs_h7_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # PLOT 3: Step-by-step MAE Error Progression h=1..7 (CTR.VN)
    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=180)
    steps_x = np.arange(1, 8)
    ax.plot(steps_x, df_steps["MAE_LR"], marker="o", lw=2.0, label="Linear Regression", color="#2563eb")
    ax.plot(steps_x, df_steps["MAE_ARIMA"], marker="s", lw=2.0, label="ARIMA(5,1,0)", color="#16a34a")
    ax.plot(steps_x, df_steps["MAE_LSTM"], marker="^", lw=2.2, label="LSTM", color="#f59e0b")
    ax.plot(steps_x, df_steps["MAE_CNN"], marker="d", lw=2.2, label="1D-CNN", color="#dc2626")
    ax.set_xticks(steps_x)
    ax.set_xticklabels([f"h={i}" for i in steps_x], fontweight="bold")
    ax.set_xlabel("Bước Dự Báo Trong Chân Trời H=7 (h = 1 -> 7)", fontsize=10.5)
    ax.set_ylabel("Sai Số Tuyệt Đối MAE (VND)", fontsize=10.5)
    ax.set_title("CTR.VN (L=5) — Hiện Tượng Lan Truyền Sai Số Tích Lũy Theo Từng Bước h = 1 -> 7", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=10, frameon=True)
    plt.savefig(plots_dir / "multistep_error_progression_by_step.png", dpi=200, bbox_inches="tight")
    plt.close()

    # PLOT 4: 2x4 Multi-Step Scatter Matrix (Row 0 = H=5, Row 1 = H=7) x 4 Models on CTR.VN
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.2), dpi=180)
    plt.subplots_adjust(hspace=0.42, wspace=0.25, top=0.86, bottom=0.08)
    fig.suptitle("CTR.VN (L=5) — Ma Trận Phân Tán Giá Thực Tế vs Dự Báo Đa Bước (Hàng 1: H=5 | Hàng 2: H=7)", fontsize=15, fontweight="bold", y=0.96)

    for r_idx, H_val in enumerate(HORIZONS):
        y_t = scatter_data[H_val]["y_real"]
        mn, mx = y_t.min(), y_t.max()
        pad = (mx - mn) * 0.05
        for c_idx, mname in enumerate(MODELS_LIST):
            ax = axes[r_idx, c_idx]
            yp = scatter_data[H_val][mname]
            r2_v = 1.0 - np.sum((y_t - yp) ** 2) / np.sum((y_t - np.mean(y_t)) ** 2)
            mae_v = np.mean(np.abs(y_t - yp))
            ax.scatter(y_t, yp, alpha=0.35, s=16, color=colors[mname], edgecolors="none")
            ax.plot([mn - pad, mx + pad], [mn - pad, mx + pad], "r--", lw=1.4, label="y = x")
            poly = np.polyfit(y_t, yp, 1)
            ax.plot([mn, mx], np.polyval(poly, [mn, mx]), "b-", lw=1.2, label=f"Fit: {poly[0]:.2f}x")
            ax.set_xlim(mn - pad, mx + pad)
            ax.set_ylim(mn - pad, mx + pad)
            ax.set_title(f"H={H_val} — {mname}\nR² = {r2_v:.3f} | MAE = {mae_v:,.0f} VND", fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Thực Tế (VND)", fontsize=9)
            ax.set_ylabel("Dự Báo (VND)" if c_idx == 0 else "", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.4)
            if r_idx == 0 and c_idx == 0:
                ax.legend(loc="upper left", fontsize=8.5)

    plt.savefig(plots_dir / "multistep_scatter_actual_vs_predicted.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("ALL CTR.VN (L=5, H=5 & H=7) EXPERIMENTS & PLOTS COMPLETED CLEANLY!")


if __name__ == "__main__":
    main()
