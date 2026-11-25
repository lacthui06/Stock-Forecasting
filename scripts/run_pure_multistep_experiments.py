"""
Pure Multi-Step (H=5 and H=7) Experiments for 04_multi_step_extension.ipynb.
Cases: L=5, H=5 | L=5, H=7 | L=20, H=5 | L=20, H=7
Tickers: NVDA, VIC.VN, CTR.VN
Models: Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN
Zero H=1 pollution! Zero duplicated CV from notebook 03!
"""

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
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

tickers = ["NVDA", "VIC.VN", "CTR.VN"]
multistep_cases = [(5, 5), (5, 7), (20, 5), (20, 7)]
models_list = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]

def make_w(series, L, H):
    X, Y = [], []
    for i in range(len(series) - L - H + 1):
        X.append(series[i:i+L])
        Y.append(series[i+L:i+L+H])
    return np.array(X), np.array(Y)

def train_torch_model(model, X_tr, Y_tr, epochs=15, lr=0.005):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.HuberLoss()
    ldr = DataLoader(TensorDataset(torch.tensor(X_tr).float(), torch.tensor(Y_tr).float()), batch_size=32, shuffle=True)
    model.train()
    for ep in range(epochs):
        for bx, by in ldr:
            opt.zero_grad()
            l = crit(model(bx), by)
            l.backward()
            opt.step()
    model.eval()
    return model

print("Starting 48 pure multi-step experiments (H=5 and H=7)...")
all_48_results = []
step_progression_results = []
trajectories_data = {tk: {} for tk in tickers}
scatter_data = {tk: {} for tk in tickers}

for tk in tickers:
    df = pd.read_csv(f"data/raw/{tk}.csv", index_col=0, parse_dates=True).dropna()
    c_vals = df['Close'].values
    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    
    arima = ArimaBaseline(order=(5, 1, 0))
    arima.fit(c_vals[:n_tr])
    
    for (L, H) in multistep_cases:
        X_all, Y_all = make_w(c_vals, L, H)
        split_idx = n_tr - L
        X_tr, Y_tr = X_all[:split_idx], Y_all[:split_idx]
        X_te, Y_te = X_all[split_idx + n_va:], Y_all[split_idx + n_va:]
        
        y_real_flat = Y_te.ravel()
        y_orig_flat = np.repeat(X_te[:, -1], H)
        
        # 1. Linear Regression
        tr_m, tr_s = X_tr.mean(), X_tr.std()
        lr = LinearRegressionBaseline(lookback=L, horizon=H)
        lr.fit((X_tr - tr_m) / tr_s, (Y_tr - tr_m) / tr_s)
        pred_lr = (lr.predict((X_te - tr_m) / tr_s) * tr_s + tr_m)
        m_lr = calculate_metrics(y_real_flat, pred_lr.ravel(), y_orig_flat)
        all_48_results.append({
            "Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "Linear Regression",
            "RMSE": round(m_lr.rmse, 3), "MAE": round(m_lr.mae, 3), "MAPE (%)": round(m_lr.mape, 2), "R2": round(m_lr.r2, 3), "DA (%)": round(m_lr.directional_accuracy, 2)
        })
        
        # 2. ARIMA(5,1,0)
        pred_arima = arima.predict(X_te, horizon=H)[:, :H]
        m_ar = calculate_metrics(y_real_flat, pred_arima.ravel(), y_orig_flat)
        all_48_results.append({
            "Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "ARIMA(5,1,0)",
            "RMSE": round(m_ar.rmse, 3), "MAE": round(m_ar.mae, 3), "MAPE (%)": round(m_ar.mape, 2), "R2": round(m_ar.r2, 3), "DA (%)": round(m_ar.directional_accuracy, 2)
        })
        
        # Log Returns for DL
        X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
        Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
        X_te_ret = np.log(X_te[:, 1:] / X_te[:, :-1])[:, :, np.newaxis]
        
        # 3. LSTM
        torch.manual_seed(42)
        lstm = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H)
        lstm = train_torch_model(lstm, X_tr_ret, Y_tr_ret, epochs=15, lr=0.005)
        with torch.no_grad():
            p_ret_lstm = lstm(torch.tensor(X_te_ret).float()).numpy()
        pred_lstm = (X_te[:, -1:] * np.exp(p_ret_lstm))
        m_lstm = calculate_metrics(y_real_flat, pred_lstm.ravel(), y_orig_flat)
        all_48_results.append({
            "Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "LSTM",
            "RMSE": round(m_lstm.rmse, 3), "MAE": round(m_lstm.mae, 3), "MAPE (%)": round(m_lstm.mape, 2), "R2": round(m_lstm.r2, 3), "DA (%)": round(m_lstm.directional_accuracy, 2)
        })
        
        # 4. 1D-CNN
        torch.manual_seed(42)
        cnn = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=H)
        cnn = train_torch_model(cnn, X_tr_ret, Y_tr_ret, epochs=15, lr=0.005)
        with torch.no_grad():
            p_ret_cnn = cnn(torch.tensor(X_te_ret).float()).numpy()
        pred_cnn = (X_te[:, -1:] * np.exp(p_ret_cnn))
        m_cnn = calculate_metrics(y_real_flat, pred_cnn.ravel(), y_orig_flat)
        all_48_results.append({
            "Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "1D-CNN",
            "RMSE": round(m_cnn.rmse, 3), "MAE": round(m_cnn.mae, 3), "MAPE (%)": round(m_cnn.mape, 2), "R2": round(m_cnn.r2, 3), "DA (%)": round(m_cnn.directional_accuracy, 2)
        })
        
        # Store for plotting (L=20 case)
        if L == 20:
            trajectories_data[tk][H] = {
                "y_real": Y_te,
                "pred_lr": pred_lr,
                "pred_arima": pred_arima,
                "pred_lstm": pred_lstm,
                "pred_cnn": pred_cnn
            }
            if H == 5:
                scatter_data[tk] = {
                    "y_real": y_real_flat,
                    "Linear Regression": pred_lr.ravel(),
                    "ARIMA(5,1,0)": pred_arima.ravel(),
                    "LSTM": pred_lstm.ravel(),
                    "1D-CNN": pred_cnn.ravel()
                }
            if H == 7:
                # Step-by-step error progression (MAE per step h=1..7)
                for h_step in range(1, 8):
                    step_progression_results.append({
                        "Mã CP": tk, "Step": f"h={h_step}",
                        "MAE_LR": round(np.mean(np.abs(Y_te[:, h_step-1] - pred_lr[:, h_step-1])), 3),
                        "MAE_ARIMA": round(np.mean(np.abs(Y_te[:, h_step-1] - pred_arima[:, h_step-1])), 3),
                        "MAE_LSTM": round(np.mean(np.abs(Y_te[:, h_step-1] - pred_lstm[:, h_step-1])), 3),
                        "MAE_CNN": round(np.mean(np.abs(Y_te[:, h_step-1] - pred_cnn[:, h_step-1])), 3)
                    })

df_48 = pd.DataFrame(all_48_results)
df_48.to_csv("outputs/published/multistep_h5_h7_results.csv", index=False)
print("Finished 48 multi-step experiments! Total rows:", len(df_48))

df_steps = pd.DataFrame(step_progression_results)
df_steps.to_csv("outputs/published/multistep_step_by_step_metrics.csv", index=False)
print("Saved step-by-step metrics! Total rows:", len(df_steps))

# ==========================================
# PLOT 1: Multi-Step Trajectories (H=5 vs H=7) 3x2 Grid
# ==========================================
print("Generating Plot 1: multistep_h5_vs_h7_trajectories.png...")
fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=False)
plt.subplots_adjust(hspace=0.45, wspace=0.20, top=0.92, bottom=0.08)
fig.suptitle("Ma Trận Quỹ Đạo Dự Báo Đa Bước Chuyên Sâu: H=5 (1 Tuần) vs H=7 (7 Phiên)", fontsize=16, fontweight='bold', y=0.97)

units = {"NVDA": "USD", "VIC.VN": "VND", "CTR.VN": "VND"}
colors = {"Actual": "black", "Linear Regression": "#1f77b4", "ARIMA(5,1,0)": "#2ca02c", "LSTM": "#ff7f0e", "1D-CNN": "#d62728"}

for r_idx, tk in enumerate(tickers):
    for c_idx, H_val in enumerate([5, 7]):
        ax = axes[r_idx, c_idx]
        data_h = trajectories_data[tk][H_val]
        # Plot last 100 test points
        y_r = data_h["y_real"][:, 0][-100:]
        p_lr = data_h["pred_lr"][:, 0][-100:]
        p_ar = data_h["pred_arima"][:, 0][-100:]
        p_ls = data_h["pred_lstm"][:, 0][-100:]
        p_cn = data_h["pred_cnn"][:, 0][-100:]
        x_axis = np.arange(len(y_r))
        
        ax.plot(x_axis, y_r, label="Actual Price", color=colors["Actual"], linewidth=2.0)
        ax.plot(x_axis, p_lr, label="Linear Regression", color=colors["Linear Regression"], linestyle="--", alpha=0.85)
        ax.plot(x_axis, p_ar, label="ARIMA(5,1,0)", color=colors["ARIMA(5,1,0)"], linestyle="-.", alpha=0.85)
        ax.plot(x_axis, p_ls, label="LSTM", color=colors["LSTM"], linestyle=":", linewidth=2.0, alpha=0.9)
        ax.plot(x_axis, p_cn, label="1D-CNN", color=colors["1D-CNN"], linestyle="-", linewidth=1.5, alpha=0.85)
        
        ax.set_title(f"Mã: {tk} | Chân Trời H={H_val} ({H_val} phiên)", fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel("Phiên Giao Dịch (Holdout Test)", fontsize=10)
        ax.set_ylabel(f"Giá Đóng Cửa ({units[tk]})", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.tick_params(axis='x', rotation=30)
        if r_idx == 0 and c_idx == 0:
            ax.legend(loc="upper left", frameon=True, fontsize=9)

plt.savefig("outputs/published/plots/multistep_h5_vs_h7_trajectories.png", dpi=300, bbox_inches='tight')
plt.close()
print("Saved outputs/published/plots/multistep_h5_vs_h7_trajectories.png")

# ==========================================
# PLOT 2: R^2 Comparison (H=5 vs H=7) 3x1 Grid
# ==========================================
print("Generating Plot 2: multistep_r2_h5_vs_h7_comparison.png...")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
plt.subplots_adjust(hspace=0.40, top=0.92, bottom=0.08)
fig.suptitle("So Sánh Trực Diện Năng Lực Giải Thích Phương Sai R² Giữa H=5 và H=7 (Lookback L=20)", fontsize=15, fontweight='bold', y=0.96)

bar_width = 0.35
for idx, tk in enumerate(tickers):
    ax = axes[idx]
    sub_df = df_48[(df_48["Mã CP"] == tk) & (df_48["Lookback"] == "L=20")]
    r2_h5 = [sub_df[(sub_df["Horizon"] == "H=5") & (sub_df["Mô Hình"] == m)]["R2"].values[0] for m in models_list]
    r2_h7 = [sub_df[(sub_df["Horizon"] == "H=7") & (sub_df["Mô Hình"] == m)]["R2"].values[0] for m in models_list]
    
    x = np.arange(len(models_list))
    b1 = ax.bar(x - bar_width/2, r2_h5, bar_width, label="Horizon H=5 (1 tuần)", color="#2b5c8f", alpha=0.85)
    b2 = ax.bar(x + bar_width/2, r2_h7, bar_width, label="Horizon H=7 (7 phiên)", color="#d95f02", alpha=0.85)
    
    # Add values on top of bars
    for b in b1:
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width()/2, b.get_height()), ha='center', va='bottom', fontsize=9, xytext=(0, 2), textcoords="offset points")
    for b in b2:
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width()/2, b.get_height()), ha='center', va='bottom', fontsize=9, xytext=(0, 2), textcoords="offset points")
    
    ax.set_title(f"Mã: {tk} (Suy Giảm R² Khi Tăng Chân Trời)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Hệ Số Xác Định R²", fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5, axis='y')
    if idx == 0:
        ax.legend(loc="upper right", frameon=True, fontsize=10)

axes[-1].set_xticks(np.arange(len(models_list)))
axes[-1].set_xticklabels(models_list, fontsize=11, fontweight='bold')
plt.savefig("outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png", dpi=300, bbox_inches='tight')
plt.close()
print("Saved outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png")

# ==========================================
# PLOT 3: Step-by-Step Error Progression (h=1..7)
# ==========================================
print("Generating Plot 3: multistep_error_progression_by_step.png...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
plt.subplots_adjust(wspace=0.25, top=0.85, bottom=0.15)
fig.suptitle("Hiện Tượng Lan Truyền Sai Số Tích Lũy Theo Từng Bước Dự Báo (h = 1 -> 7)", fontsize=14, fontweight='bold', y=0.96)

for idx, tk in enumerate(tickers):
    ax = axes[idx]
    tk_steps = df_steps[df_steps["Mã CP"] == tk]
    steps_x = np.arange(1, 8)
    ax.plot(steps_x, tk_steps["MAE_LR"], marker='o', label="Linear Regression", color="#1f77b4")
    ax.plot(steps_x, tk_steps["MAE_ARIMA"], marker='s', label="ARIMA(5,1,0)", color="#2ca02c")
    ax.plot(steps_x, tk_steps["MAE_LSTM"], marker='^', label="LSTM", color="#ff7f0e", linewidth=2.0)
    ax.plot(steps_x, tk_steps["MAE_CNN"], marker='d', label="1D-CNN", color="#d62728", linewidth=2.0)
    
    ax.set_title(f"Mã: {tk}", fontsize=12, fontweight='bold')
    ax.set_xlabel("Bước Dự Báo (h)", fontsize=10)
    ax.set_ylabel(f"Sai Số Tuyệt Đối MAE ({units[tk]})", fontsize=10)
    ax.set_xticks(steps_x)
    ax.grid(True, linestyle="--", alpha=0.5)
    if idx == 0:
        ax.legend(loc="upper left", frameon=True, fontsize=9)

plt.savefig("outputs/published/plots/multistep_error_progression_by_step.png", dpi=300, bbox_inches='tight')
plt.close()
print("Saved outputs/published/plots/multistep_error_progression_by_step.png")

# ==========================================
# PLOT 4: Multi-Step Scatter Plot Actual vs Predicted (H=5)
# ==========================================
print("Generating Plot 4: multistep_scatter_actual_vs_predicted.png...")
fig, axes = plt.subplots(3, 4, figsize=(20, 14.5))
plt.subplots_adjust(hspace=0.48, wspace=0.25, top=0.885, bottom=0.06)
fig.suptitle("Ma Trận Phân Tán Giá Thực Tế vs Dự Báo Đa Bước (Horizon H=5, Lookback L=20)", fontsize=16, fontweight='bold', y=0.965)

for r_idx, tk in enumerate(tickers):
    y_true = scatter_data[tk]["y_real"]
    min_v, max_v = y_true.min(), y_true.max()
    pad = (max_v - min_v) * 0.05
    for c_idx, model_name in enumerate(models_list):
        ax = axes[r_idx, c_idx]
        y_pred = scatter_data[tk][model_name]
        
        # Calculate R^2 for title
        r2_val = 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2)
        
        # Scatter points
        ax.scatter(y_true, y_pred, alpha=0.45, s=18, color="#1f77b4" if "Regression" in model_name else ("#2ca02c" if "ARIMA" in model_name else ("#ff7f0e" if "LSTM" in model_name else "#d62728")))
        
        # y=x line
        ax.plot([min_v - pad, max_v + pad], [min_v - pad, max_v + pad], 'r--', linewidth=1.5, label="Đường Lý Tưởng y=x")
        
        # Regression fit line
        poly = np.polyfit(y_true, y_pred, 1)
        ax.plot([min_v, max_v], np.polyval(poly, [min_v, max_v]), 'b-', linewidth=1.2, label=f"Fit: y={poly[0]:.2f}x+{poly[1]:.1f}")
        
        ax.set_xlim(min_v - pad, max_v + pad)
        ax.set_ylim(min_v - pad, max_v + pad)
        ax.set_title(f"{tk} — {model_name}\n$R^2 = {r2_val:.3f}$", fontsize=11, fontweight='bold')
        ax.set_xlabel(f"Giá Thực Tế ({units[tk]})", fontsize=9)
        ax.set_ylabel(f"Giá Dự Báo ({units[tk]})", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        if r_idx == 0 and c_idx == 0:
            ax.legend(loc="upper left", fontsize=8)

plt.savefig("outputs/published/plots/multistep_scatter_actual_vs_predicted.png", dpi=300, bbox_inches='tight')
plt.close()
print("Saved outputs/published/plots/multistep_scatter_actual_vs_predicted.png")
print("ALL MULTI-STEP EXPERIMENTS AND PLOTS GENERATED SUCCESSFULLY!")
