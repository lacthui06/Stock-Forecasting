"""
Clean and compute REAL outputs for 03_modeling.ipynb (STRICTLY H=1).
Cases: L=5, H=1 and L=20, H=1.
Tickers: NVDA, VIC.VN, CTR.VN.
Models: Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN.

Generates:
1. Single-split Benchmark Table (24 rows: 3 tickers x 2 cases x 4 models).
2. Expanding Window CV Table on H=1 (Summary + Heatmap).
3. Specialized H=1 plots:
   - outputs/published/plots/h1_single_step_trajectories.png
   - outputs/published/plots/h1_scatter_actual_vs_predicted.png
   - outputs/published/plots/h1_residual_distribution.png
   - outputs/published/plots/h1_cv_heatmap_summary.png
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
h1_cases = [(5, 1), (20, 1)]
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

# ==========================================
# PART 1: 24 EXPERIMENTS FOR SINGLE-SPLIT H=1
# ==========================================
all_24_results = []
h1_trajectories = {}
h1_scatter_data = {}

for tk in tickers:
    df = pd.read_csv(f"data/raw/{tk}.csv", index_col=0, parse_dates=True).dropna()
    c_vals = df['Close'].values
    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    
    # Train ARIMA on train split
    arima = ArimaBaseline(order=(5, 1, 0))
    arima.fit(c_vals[:n_tr])
    
    for (L, H) in h1_cases:
        X_all, Y_all = make_w(c_vals, L, H)
        split_idx = n_tr - L
        X_tr, Y_tr = X_all[:split_idx], Y_all[:split_idx]
        X_te, Y_te = X_all[split_idx + n_va:], Y_all[split_idx + n_va:]
        
        y_real = Y_te.ravel()
        y_orig = np.repeat(X_te[:, -1], H)
        
        # 1. Linear Regression
        tr_m, tr_s = X_tr.mean(), X_tr.std()
        lr = LinearRegressionBaseline(lookback=L, horizon=H)
        lr.fit((X_tr - tr_m) / tr_s, (Y_tr - tr_m) / tr_s)
        pred_lr = (lr.predict((X_te - tr_m) / tr_s) * tr_s + tr_m).ravel()
        m_lr = calculate_metrics(y_real, pred_lr, y_orig)
        all_24_results.append({"Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "Linear Regression", "RMSE": round(m_lr.rmse, 3), "MAE": round(m_lr.mae, 3), "MAPE (%)": round(m_lr.mape, 2), "R2": round(m_lr.r2, 3), "DA (%)": round(m_lr.directional_accuracy, 2)})
        
        # 2. ARIMA(5,1,0)
        pred_arima = arima.predict(X_te, horizon=H)[:, :H].ravel()
        m_ar = calculate_metrics(y_real, pred_arima, y_orig)
        all_24_results.append({"Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "ARIMA(5,1,0)", "RMSE": round(m_ar.rmse, 3), "MAE": round(m_ar.mae, 3), "MAPE (%)": round(m_ar.mape, 2), "R2": round(m_ar.r2, 3), "DA (%)": round(m_ar.directional_accuracy, 2)})
        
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
        pred_lstm = (X_te[:, -1:] * np.exp(p_ret_lstm)).ravel()
        m_lstm = calculate_metrics(y_real, pred_lstm, y_orig)
        all_24_results.append({"Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "LSTM", "RMSE": round(m_lstm.rmse, 3), "MAE": round(m_lstm.mae, 3), "MAPE (%)": round(m_lstm.mape, 2), "R2": round(m_lstm.r2, 3), "DA (%)": round(m_lstm.directional_accuracy, 2)})
        
        # 4. 1D-CNN
        torch.manual_seed(42)
        cnn = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=H)
        cnn = train_torch_model(cnn, X_tr_ret, Y_tr_ret, epochs=15, lr=0.005)
        with torch.no_grad():
            p_ret_cnn = cnn(torch.tensor(X_te_ret).float()).numpy()
        pred_cnn = (X_te[:, -1:] * np.exp(p_ret_cnn)).ravel()
        m_cnn = calculate_metrics(y_real, pred_cnn, y_orig)
        all_24_results.append({"Mã CP": tk, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": "1D-CNN", "RMSE": round(m_cnn.rmse, 3), "MAE": round(m_cnn.mae, 3), "MAPE (%)": round(m_cnn.mape, 2), "R2": round(m_cnn.r2, 3), "DA (%)": round(m_cnn.directional_accuracy, 2)})
        
        if L == 20:
            h1_trajectories[tk] = {"y_real": y_real, "pred_lr": pred_lr, "pred_arima": pred_arima, "pred_lstm": pred_lstm, "pred_cnn": pred_cnn}
            h1_scatter_data[tk] = {"y_real": y_real, "Linear Regression": pred_lr, "ARIMA(5,1,0)": pred_arima, "LSTM": pred_lstm, "1D-CNN": pred_cnn}

df_24_h1 = pd.DataFrame(all_24_results)
df_24_h1.to_csv("outputs/published/h1_single_step_results.csv", index=False)
print("Finished 24 H=1 single-step experiments! Total rows:", len(df_24_h1))

# ==========================================
# PART 2: EXPANDING WINDOW CV STRICTLY ON H=1
# ==========================================
cv_h1_results = []
L_cv = 20
H_cv = 1

for tk in tickers:
    df = pd.read_csv(f"data/raw/{tk}.csv", index_col=0, parse_dates=True).dropna()
    c_vals = df['Close'].values
    n = len(c_vals)
    n_test = int(n * 0.15)
    n_dev = n - n_test
    dev_close = c_vals[:n_dev]
    
    f1_end = int(n_dev * 0.55)
    f2_end = int(n_dev * 0.78)
    folds_def = [
        ('Fold 1', 0, f1_end, f2_end),
        ('Fold 2', 0, f2_end, int(n_dev * 0.90)),
        ('Fold 3', 0, int(n_dev * 0.90), n_dev),
    ]
    
    X_te_all, Y_te_all = make_w(c_vals[n_dev - L_cv:], L_cv, H_cv)
    y_test_real = Y_te_all.ravel()
    y_test_orig = np.repeat(X_te_all[:, -1], H_cv)
    
    for fname, s_tr, e_tr, e_va in folds_def:
        tr_data = c_vals[s_tr:e_tr]
        va_data = c_vals[e_tr - L_cv:e_va]
        X_tr, Y_tr = make_w(tr_data, L_cv, H_cv)
        X_va, Y_va = make_w(va_data, L_cv, H_cv)
        y_va_real = Y_va.ravel()
        y_va_orig = np.repeat(X_va[:, -1], H_cv)
        
        # LR
        tr_m, tr_s = X_tr.mean(), X_tr.std()
        lr = LinearRegressionBaseline(lookback=L_cv, horizon=H_cv)
        lr.fit((X_tr - tr_m) / tr_s, (Y_tr - tr_m) / tr_s)
        p_lr = (lr.predict((X_va - tr_m) / tr_s) * tr_s + tr_m).ravel()
        m_lr = calculate_metrics(y_va_real, p_lr, y_va_orig)
        cv_h1_results.append({"Mã CP": tk, "Chiến Lược": "TH1: Cold Start", "Fold": fname, "Mô Hình": "Linear Regression", "RMSE": round(m_lr.rmse, 3), "MAE": round(m_lr.mae, 3), "R2": round(m_lr.r2, 3), "DA (%)": round(m_lr.directional_accuracy, 2)})
        
        # ARIMA
        arima = ArimaBaseline(order=(5, 1, 0))
        arima.fit(tr_data)
        p_ar = arima.predict(X_va, horizon=H_cv)[:, :H_cv].ravel()
        m_ar = calculate_metrics(y_va_real, p_ar, y_va_orig)
        cv_h1_results.append({"Mã CP": tk, "Chiến Lược": "TH1: Cold Start", "Fold": fname, "Mô Hình": "ARIMA(5,1,0)", "RMSE": round(m_ar.rmse, 3), "MAE": round(m_ar.mae, 3), "R2": round(m_ar.r2, 3), "DA (%)": round(m_ar.directional_accuracy, 2)})
        
        # DL Return
        X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
        Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
        X_va_ret = np.log(X_va[:, 1:] / X_va[:, :-1])[:, :, np.newaxis]
        
        # LSTM Cold
        torch.manual_seed(42)
        lstm = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H_cv)
        lstm = train_torch_model(lstm, X_tr_ret, Y_tr_ret, epochs=15, lr=0.005)
        with torch.no_grad():
            p_ret_lstm = lstm(torch.tensor(X_va_ret).float()).numpy()
        p_lstm = (X_va[:, -1:] * np.exp(p_ret_lstm)).ravel()
        m_lstm = calculate_metrics(y_va_real, p_lstm, y_va_orig)
        cv_h1_results.append({"Mã CP": tk, "Chiến Lược": "TH1: Cold Start", "Fold": fname, "Mô Hình": "LSTM", "RMSE": round(m_lstm.rmse, 3), "MAE": round(m_lstm.mae, 3), "R2": round(m_lstm.r2, 3), "DA (%)": round(m_lstm.directional_accuracy, 2)})
        
        # 1D-CNN Cold
        torch.manual_seed(42)
        cnn = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=H_cv)
        cnn = train_torch_model(cnn, X_tr_ret, Y_tr_ret, epochs=15, lr=0.005)
        with torch.no_grad():
            p_ret_cnn = cnn(torch.tensor(X_va_ret).float()).numpy()
        p_cnn = (X_va[:, -1:] * np.exp(p_ret_cnn)).ravel()
        m_cnn = calculate_metrics(y_va_real, p_cnn, y_va_orig)
        cv_h1_results.append({"Mã CP": tk, "Chiến Lược": "TH1: Cold Start", "Fold": fname, "Mô Hình": "1D-CNN", "RMSE": round(m_cnn.rmse, 3), "MAE": round(m_cnn.mae, 3), "R2": round(m_cnn.r2, 3), "DA (%)": round(m_cnn.directional_accuracy, 2)})

    # Final Holdout Test
    X_dev, Y_dev = make_w(dev_close, L_cv, H_cv)
    dev_m, dev_s = X_dev.mean(), X_dev.std()
    lr = LinearRegressionBaseline(lookback=L_cv, horizon=H_cv)
    lr.fit((X_dev - dev_m) / dev_s, (Y_dev - dev_m) / dev_s)
    p_lr_te = (lr.predict((X_te_all - dev_m) / dev_s) * dev_s + dev_m).ravel()
    m_lr_te = calculate_metrics(y_test_real, p_lr_te, y_test_orig)
    cv_h1_results.append({"Mã CP": tk, "Chiến Lược": "TH1: Cold Start", "Fold": "Holdout Test", "Mô Hình": "Linear Regression", "RMSE": round(m_lr_te.rmse, 3), "MAE": round(m_lr_te.mae, 3), "R2": round(m_lr_te.r2, 3), "DA (%)": round(m_lr_te.directional_accuracy, 2)})
    
    arima_fin = ArimaBaseline(order=(5, 1, 0))
    arima_fin.fit(dev_close)
    p_ar_te = arima_fin.predict(X_te_all, horizon=H_cv)[:, :H_cv].ravel()
    m_ar_te = calculate_metrics(y_test_real, p_ar_te, y_test_orig)
    cv_h1_results.append({"Mã CP": tk, "Chiến Lược": "TH1: Cold Start", "Fold": "Holdout Test", "Mô Hình": "ARIMA(5,1,0)", "RMSE": round(m_ar_te.rmse, 3), "MAE": round(m_ar_te.mae, 3), "R2": round(m_ar_te.r2, 3), "DA (%)": round(m_ar_te.directional_accuracy, 2)})
    
    X_dev_ret = np.log(X_dev[:, 1:] / X_dev[:, :-1])[:, :, np.newaxis]
    Y_dev_ret = np.log(Y_dev / X_dev[:, -1:])
    X_te_ret = np.log(X_te_all[:, 1:] / X_te_all[:, :-1])[:, :, np.newaxis]
    torch.manual_seed(42)
    lstm_fin = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H_cv)
    lstm_fin = train_torch_model(lstm_fin, X_dev_ret, Y_dev_ret, epochs=15, lr=0.005)
    with torch.no_grad():
        p_ret_lstm_te = lstm_fin(torch.tensor(X_te_ret).float()).numpy()
    p_lstm_te = (X_te_all[:, -1:] * np.exp(p_ret_lstm_te)).ravel()
    m_lstm_te = calculate_metrics(y_test_real, p_lstm_te, y_test_orig)
    cv_h1_results.append({"Mã CP": tk, "Chiến Lược": "TH1: Cold Start", "Fold": "Holdout Test", "Mô Hình": "LSTM", "RMSE": round(m_lstm_te.rmse, 3), "MAE": round(m_lstm_te.mae, 3), "R2": round(m_lstm_te.r2, 3), "DA (%)": round(m_lstm_te.directional_accuracy, 2)})

df_cv_h1 = pd.DataFrame(cv_h1_results)
df_cv_h1.to_csv("outputs/published/h1_cv_expanding_results.csv", index=False)
print("Finished H=1 expanding CV! Total rows:", len(df_cv_h1))

# ==========================================
# PLOT 1: H=1 TRAJECTORIES (3 Tickers x 1 Col)
# ==========================================
fig, axes = plt.subplots(3, 1, figsize=(14, 11), dpi=150)
plt.subplots_adjust(hspace=0.40)

for idx, tk in enumerate(tickers):
    ax = axes[idx]
    d = h1_trajectories[tk]
    unit = "USD" if tk == "NVDA" else "VND"
    y_sub = d["y_real"][-80:]
    x_axis = np.arange(len(y_sub))
    
    ax.plot(x_axis, y_sub, 'k-', linewidth=2.0, label='Giá Thực Tế (Actual)' if idx==0 else '')
    ax.plot(x_axis, d["pred_lr"][-80:], color='#1f77b4', linestyle='--', alpha=0.85, label='Linear Regression' if idx==0 else '')
    ax.plot(x_axis, d["pred_arima"][-80:], color='#7f7f7f', linestyle=':', alpha=0.8, label='ARIMA(5,1,0)' if idx==0 else '')
    ax.plot(x_axis, d["pred_lstm"][-80:], color='#2ca02c', linestyle='-.', alpha=0.85, label='LSTM' if idx==0 else '')
    ax.plot(x_axis, d["pred_cnn"][-80:], color='#d62728', linestyle='-', alpha=0.75, label='1D-CNN' if idx==0 else '')
    
    ax.set_title(f"{tk} — Quỹ Đạo Dự Báo Đơn Bước H=1 (80 Phiên Kiểm Thử Cuối)", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"Giá Cổ Phiếu ({unit})", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    if idx == 2:
        ax.set_xlabel("Số Phiên Giao Dịch", fontsize=10)

fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, fontsize=11, frameon=True)
plt.savefig("outputs/published/plots/h1_single_step_trajectories.png", bbox_inches="tight")
plt.close()
print("Saved h1_single_step_trajectories.png")

# ==========================================
# PLOT 2: SCATTER PLOT H=1 (3 Rows x 4 Cols)
# ==========================================
fig, axes = plt.subplots(3, 4, figsize=(20, 14), dpi=150)
plt.subplots_adjust(hspace=0.35, wspace=0.25)
col_colors = {"Linear Regression": "#1f77b4", "ARIMA(5,1,0)": "#7f7f7f", "LSTM": "#2ca02c", "1D-CNN": "#d62728"}

for r_idx, tk in enumerate(tickers):
    data_tk = h1_scatter_data[tk]
    y_t = data_tk["y_real"]
    unit = "USD" if tk == "NVDA" else "VND"
    for c_idx, m_name in enumerate(models_list):
        ax = axes[r_idx, c_idx]
        y_p = data_tk[m_name]
        m_calc = calculate_metrics(y_t, y_p, np.repeat(y_t, 1))
        
        ax.scatter(y_t, y_p, alpha=0.4, color=col_colors[m_name], edgecolors='none', s=25, label='Điểm Dự Báo')
        min_v = min(np.min(y_t), np.min(y_p))
        max_v = max(np.max(y_t), np.max(y_p))
        ax.plot([min_v, max_v], [min_v, max_v], 'k--', linewidth=1.5, label='y = x (Chuẩn)')
        poly = np.polyfit(y_t, y_p, 1)
        ax.plot([min_v, max_v], np.polyval(poly, [min_v, max_v]), color='orange', linewidth=1.8, label='Trend Fit')
        
        ax.set_title(f"{tk} — {m_name}\nR² = {m_calc.r2:.3f} | RMSE = {m_calc.rmse:.2f} {unit}", fontsize=11, fontweight='bold')
        ax.set_xlabel(f"Thực Tế ({unit})", fontsize=10)
        ax.set_ylabel(f"Dự Báo ({unit})", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        if r_idx == 0 and c_idx == 0:
            ax.legend(loc='upper left', fontsize=8, framealpha=0.85)

fig.suptitle("Ma Trận Phân Tán Giá Thực Tế vs Dự Báo (Scatter Plot H=1) Trên Test Set", fontsize=14, fontweight='bold', y=0.995)
plt.savefig("outputs/published/plots/h1_scatter_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("Saved h1_scatter_actual_vs_predicted.png")

# ==========================================
# PLOT 3: PERFORMANCE HEATMAP CV H=1 (1 Row x 3 Cols)
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)
plt.subplots_adjust(wspace=0.25)
stages = ['Fold 1', 'Fold 2', 'Fold 3', 'Holdout Test']

for idx, tk in enumerate(tickers):
    ax = axes[idx]
    tk_df = df_cv_h1[df_cv_h1['Mã CP'] == tk]
    matrix = np.zeros((len(stages), len(models_list)))
    for r_i, st in enumerate(stages):
        for c_i, mn in enumerate(models_list):
            val = tk_df[(tk_df['Mô Hình'] == mn) & (tk_df['Fold'] == st)]['R2'].values
            matrix[r_i, c_i] = val[0] if len(val) > 0 else 0.0
            
    im = ax.imshow(matrix, cmap='RdYlGn', vmin=0.5, vmax=1.0, aspect='auto')
    for r_i in range(len(stages)):
        for c_i in range(len(models_list)):
            v = matrix[r_i, c_i]
            color = 'black' if 0.7 < v < 0.95 else 'white'
            ax.text(c_i, r_i, f'{v:.3f}', ha='center', va='center', fontsize=10, fontweight='bold', color=color)
            
    ax.set_xticks(range(len(models_list)))
    ax.set_xticklabels(models_list, rotation=30, ha='right', fontsize=9.5, fontweight='bold')
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels(stages, fontsize=10, fontweight='bold')
    ax.set_title(f'{tk} — Heatmap R² Đơn Bước H=1 Qua Các Fold', fontsize=11.5, fontweight='bold')

plt.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label='Hệ số R²')
plt.savefig("outputs/published/plots/h1_cv_heatmap_summary.png", bbox_inches="tight")
plt.close()
print("Saved h1_cv_heatmap_summary.png")
