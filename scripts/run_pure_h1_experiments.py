"""
Thực nghiệm thuần túy Đơn bước (STRICTLY H=1, L=5) trên cổ phiếu CTR.VN (VND).
Chỉ gồm 4 mô hình hiện hành: Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN.

Bao gồm:
1. Case Split 1: Chronological 70/15/15 Single-Split (Train 866, Val 185, Holdout Test 187)
   -> outputs/published/h1_single_step_results.csv
2. Case Split 2: Expanding Window Walk-Forward CV (Branch main) + TH1 Cold Start & TH2 Warm Start
   -> outputs/published/h1_cv_expanding_results.csv
3. Case Split 3: Fixed Rolling Window Walk-Forward CV (Branch rolling, 600 phiên cố định) + TH1 & TH2
   -> outputs/published/rolling_cv_th1_th2_results.csv
4. Lưu checkpoint thật & metadata cho H=1 vào outputs/published/models/ (và models/registry_h1.json)
   để ứng dụng Streamlit app.py suy luận trực tiếp trên mô hình đã huấn luyện.
"""

import copy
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
import matplotlib.colors as mcolors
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
H = 1
MODELS_LIST = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reuse_identical_artifact(path: Path, canonical_path: Path) -> Path:
    """Reuse a byte-identical baseline artifact while keeping both registry entries."""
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


def save_artifact_bundle(strategy_key: str, horizon: int, lr_mod, tr_m: float, tr_s: float, arima_mod, lstm_mod, cnn_mod, metrics_map: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_meta = {}

    # 1. Linear Regression (safe JSON weights)
    lr_path = out_dir / f"{strategy_key}_h{horizon}_linear_regression.json"
    lr_payload = {
        "model_type": "LinearRegressionBaseline",
        "ticker": TICKER,
        "lookback": L,
        "horizon": horizon,
        "tr_mean": float(tr_m),
        "tr_std": float(tr_s),
        "coef": lr_mod.model.coef_.tolist(),
        "intercept": lr_mod.model.intercept_.tolist(),
        "metrics": metrics_map.get("Linear Regression", {}),
    }
    lr_path.write_text(json.dumps(lr_payload, indent=2), encoding="utf-8")
    if strategy_key in {"expanding_th2", "rolling_th2"}:
        canonical_key = strategy_key.replace("_th2", "_th1")
        lr_path = reuse_identical_artifact(
            lr_path,
            out_dir / f"{canonical_key}_h{horizon}_linear_regression.json",
        )
    bundle_meta["Linear Regression"] = {"path": str(lr_path.as_posix()), "sha256": sha256_file(lr_path)}

    # 2. ARIMA(5,1,0) (statsmodels state pickle + summary params)
    ar_path = out_dir / f"{strategy_key}_h{horizon}_arima.pkl"
    arima_mod.results.save(str(ar_path))
    if strategy_key in {"expanding_th2", "rolling_th2"}:
        canonical_key = strategy_key.replace("_th2", "_th1")
        ar_path = reuse_identical_artifact(
            ar_path,
            out_dir / f"{canonical_key}_h{horizon}_arima.pkl",
        )
    bundle_meta["ARIMA(5,1,0)"] = {
        "path": str(ar_path.as_posix()),
        "order": list(arima_mod.order),
        "sha256": sha256_file(ar_path),
        "metrics": metrics_map.get("ARIMA(5,1,0)", {}),
    }

    # 3. LSTM (.pt state_dict + config)
    lstm_path = out_dir / f"{strategy_key}_h{horizon}_lstm.pt"
    torch.save(
        {
            "model_state_dict": lstm_mod.state_dict(),
            "arch": {"input_dim": 1, "hidden_dim": 32, "num_layers": 2, "dropout": 0.1, "horizon": horizon, "lookback": L},
            "metrics": metrics_map.get("LSTM", {}),
        },
        lstm_path,
    )
    bundle_meta["LSTM"] = {"path": str(lstm_path.as_posix()), "sha256": sha256_file(lstm_path)}

    # 4. 1D-CNN (.pt state_dict + config)
    cnn_path = out_dir / f"{strategy_key}_h{horizon}_cnn.pt"
    torch.save(
        {
            "model_state_dict": cnn_mod.state_dict(),
            "arch": {"input_dim": 1, "channels": 32, "kernel_size": 3, "dropout": 0.1, "horizon": horizon, "lookback": L},
            "metrics": metrics_map.get("1D-CNN", {}),
        },
        cnn_path,
    )
    bundle_meta["1D-CNN"] = {"path": str(cnn_path.as_posix()), "sha256": sha256_file(cnn_path)}

    return bundle_meta


def eval_stage_models(c_vals, s_tr, e_tr, s_ev, e_ev, lookback=5, horizon=1, prev_states=None, warm_epochs=12, warm_lr=0.002):
    """Evaluate TH1 (Cold Start) on all 4 models and TH2 (Warm Start) on LSTM & 1D-CNN."""
    tr_series = c_vals[s_tr:e_tr]
    ev_series = c_vals[s_ev - lookback : e_ev]
    X_tr, Y_tr = make_w(tr_series, lookback, horizon)
    X_ev, Y_ev = make_w(ev_series, lookback, horizon)
    y_ev_real = Y_ev.ravel()
    y_ev_orig = np.repeat(X_ev[:, -1], horizon)

    X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
    Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
    X_ev_ret = np.log(X_ev[:, 1:] / X_ev[:, :-1])[:, :, np.newaxis]

    rows = []
    preds = {}
    new_states = {}

    # 1. Linear Regression
    tr_m, tr_s = float(X_tr.mean()), float(X_tr.std() + 1e-8)
    lr_mod = LinearRegressionBaseline(lookback=lookback, horizon=horizon)
    lr_mod.fit((X_tr - tr_m) / tr_s, (Y_tr - tr_m) / tr_s)
    p_lr = (lr_mod.predict((X_ev - tr_m) / tr_s) * tr_s + tr_m).ravel()
    m_lr = calculate_metrics(y_ev_real, p_lr, y_ev_orig)
    rows.append(("TH1: Cold Start", "Linear Regression", m_lr))
    preds["Linear Regression (Cold)"] = p_lr

    # 2. ARIMA(5,1,0) — causal parameter-frozen sequential append(refit=False)
    arima = ArimaBaseline(order=(5, 1, 0), horizon=horizon).fit(tr_series)
    p_ar = arima.predict_rolling(c_vals, fit_end_idx=e_tr, eval_start_idx=s_ev, eval_end_idx=e_ev, horizon=horizon)[:, :horizon].ravel()
    m_ar = calculate_metrics(y_ev_real, p_ar, y_ev_orig)
    rows.append(("TH1: Cold Start", "ARIMA(5,1,0)", m_ar))
    preds["ARIMA(5,1,0) (Cold)"] = p_ar

    # 3. LSTM (TH1 Cold Start)
    lstm_cold = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=horizon)
    lstm_cold = train_torch_model(lstm_cold, X_tr_ret, Y_tr_ret, epochs=20, lr=0.005, seed=42)
    with torch.no_grad():
        p_ret = lstm_cold(torch.tensor(X_ev_ret).float()).numpy()
    p_lstm_cold = (X_ev[:, -1:] * np.exp(p_ret)).ravel()
    m_lstm_cold = calculate_metrics(y_ev_real, p_lstm_cold, y_ev_orig)
    rows.append(("TH1: Cold Start", "LSTM", m_lstm_cold))
    preds["LSTM (TH1: Cold)"] = p_lstm_cold

    # 4. 1D-CNN (TH1 Cold Start)
    cnn_cold = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=horizon)
    cnn_cold = train_torch_model(cnn_cold, X_tr_ret, Y_tr_ret, epochs=20, lr=0.005, seed=42)
    with torch.no_grad():
        p_ret = cnn_cold(torch.tensor(X_ev_ret).float()).numpy()
    p_cnn_cold = (X_ev[:, -1:] * np.exp(p_ret)).ravel()
    m_cnn_cold = calculate_metrics(y_ev_real, p_cnn_cold, y_ev_orig)
    rows.append(("TH1: Cold Start", "1D-CNN", m_cnn_cold))
    preds["1D-CNN (TH1: Cold)"] = p_cnn_cold

    # --- TH2: Warm Start (Weight Transfer for DL models) ---
    if prev_states is None:
        lstm_warm = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=horizon)
        lstm_warm = train_torch_model(lstm_warm, X_tr_ret, Y_tr_ret, epochs=20, lr=0.004, seed=101)
        cnn_warm = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=horizon)
        cnn_warm = train_torch_model(cnn_warm, X_tr_ret, Y_tr_ret, epochs=20, lr=0.004, seed=101)
    else:
        lstm_warm = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=horizon)
        lstm_warm.load_state_dict(copy.deepcopy(prev_states["LSTM"]))
        lstm_warm = train_torch_model(lstm_warm, X_tr_ret, Y_tr_ret, epochs=warm_epochs, lr=warm_lr, seed=101)

        cnn_warm = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=horizon)
        cnn_warm.load_state_dict(copy.deepcopy(prev_states["1D-CNN"]))
        cnn_warm = train_torch_model(cnn_warm, X_tr_ret, Y_tr_ret, epochs=warm_epochs, lr=warm_lr, seed=101)

    with torch.no_grad():
        p_ret_lw = lstm_warm(torch.tensor(X_ev_ret).float()).numpy()
        p_ret_cw = cnn_warm(torch.tensor(X_ev_ret).float()).numpy()
    p_lstm_warm = (X_ev[:, -1:] * np.exp(p_ret_lw)).ravel()
    p_cnn_warm = (X_ev[:, -1:] * np.exp(p_ret_cw)).ravel()

    m_lstm_warm = calculate_metrics(y_ev_real, p_lstm_warm, y_ev_orig)
    m_cnn_warm = calculate_metrics(y_ev_real, p_cnn_warm, y_ev_orig)
    rows.append(("TH2: Warm Start", "LSTM", m_lstm_warm))
    rows.append(("TH2: Warm Start", "1D-CNN", m_cnn_warm))
    preds["LSTM (TH2: Warm)"] = p_lstm_warm
    preds["1D-CNN (TH2: Warm)"] = p_cnn_warm

    new_states["LSTM"] = copy.deepcopy(lstm_warm.state_dict())
    new_states["1D-CNN"] = copy.deepcopy(cnn_warm.state_dict())

    models_pack = {
        "lr_mod": lr_mod, "tr_m": tr_m, "tr_s": tr_s,
        "arima_mod": arima,
        "lstm_cold": lstm_cold, "cnn_cold": cnn_cold,
        "lstm_warm": lstm_warm, "cnn_warm": cnn_warm,
    }
    return rows, y_ev_real, preds, new_states, models_pack


def main() -> None:
    df = pd.read_csv(f"data/raw/{TICKER}.csv", index_col=0, parse_dates=True).dropna()
    c_vals = df["Close"].values
    dates = df.index
    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_dev = n_tr + n_va
    n_te = n - n_dev

    models_out = Path("outputs/published/models")
    plots_dir = Path("outputs/published/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    registry = {}

    # ==========================================
    # PART 1: CASE SPLIT 1 (CTR.VN, L=5, H=1)
    # ==========================================
    print(f"[PART 1] Running Case Split 1 ({TICKER}, L={L}, H={H})...")
    X_all, Y_all = make_w(c_vals, L, H)
    split_idx = n_tr - L
    X_tr, Y_tr = X_all[:split_idx], Y_all[:split_idx]
    X_te, Y_te = X_all[split_idx + n_va :], Y_all[split_idx + n_va :]
    test_dates = dates[n_dev:n]

    y_real = Y_te.ravel()
    y_orig = np.repeat(X_te[:, -1], H)

    # 1. Linear Regression
    tr_m, tr_s = float(X_tr.mean()), float(X_tr.std() + 1e-8)
    lr_mod = LinearRegressionBaseline(lookback=L, horizon=H)
    lr_mod.fit((X_tr - tr_m) / tr_s, (Y_tr - tr_m) / tr_s)
    pred_lr = (lr_mod.predict((X_te - tr_m) / tr_s) * tr_s + tr_m).ravel()
    m_lr = calculate_metrics(y_real, pred_lr, y_orig)

    # 2. ARIMA(5,1,0) causal rolling
    arima_mod = ArimaBaseline(order=(5, 1, 0), horizon=H).fit(c_vals[:n_tr])
    pred_arima = arima_mod.predict_rolling(c_vals, fit_end_idx=n_tr, eval_start_idx=n_dev, eval_end_idx=n, horizon=H)[:, :H].ravel()
    m_ar = calculate_metrics(y_real, pred_arima, y_orig)

    # 3. LSTM & 1D-CNN on stationary Log-Return sequence (B, L-1=4, 1)
    X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
    Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
    X_te_ret = np.log(X_te[:, 1:] / X_te[:, :-1])[:, :, np.newaxis]

    lstm_mod = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H)
    lstm_mod = train_torch_model(lstm_mod, X_tr_ret, Y_tr_ret, epochs=20, lr=0.005, seed=42)
    with torch.no_grad():
        p_ret_lstm = lstm_mod(torch.tensor(X_te_ret).float()).numpy()
    pred_lstm = (X_te[:, -1:] * np.exp(p_ret_lstm)).ravel()
    m_lstm = calculate_metrics(y_real, pred_lstm, y_orig)

    cnn_mod = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=H)
    cnn_mod = train_torch_model(cnn_mod, X_tr_ret, Y_tr_ret, epochs=20, lr=0.005, seed=42)
    with torch.no_grad():
        p_ret_cnn = cnn_mod(torch.tensor(X_te_ret).float()).numpy()
    pred_cnn = (X_te[:, -1:] * np.exp(p_ret_cnn)).ravel()
    m_cnn = calculate_metrics(y_real, pred_cnn, y_orig)

    single_rows = []
    single_metrics_map = {}
    for mname, met in [
        ("Linear Regression", m_lr),
        ("ARIMA(5,1,0)", m_ar),
        ("LSTM", m_lstm),
        ("1D-CNN", m_cnn),
    ]:
        row = {
            "Mã CP": TICKER, "Lookback": f"L={L}", "Horizon": f"H={H}", "Mô Hình": mname,
            "RMSE": round(met.rmse, 3), "MAE": round(met.mae, 3), "MAPE (%)": round(met.mape, 2),
            "R2": round(met.r2, 3), "DA (%)": round(met.directional_accuracy, 2),
        }
        single_rows.append(row)
        single_metrics_map[mname] = row

    df_h1 = pd.DataFrame(single_rows)
    df_h1.to_csv("outputs/published/h1_single_step_results.csv", index=False)
    print(df_h1.to_string(index=False))

    registry["single_split_h1"] = save_artifact_bundle(
        "single_split", 1, lr_mod, tr_m, tr_s, arima_mod, lstm_mod, cnn_mod, single_metrics_map, models_out
    )

    # Save top-level clean models/ checkpoints for CTR.VN L=5 H=1
    legacy_models_dir = Path("models")
    legacy_models_dir.mkdir(exist_ok=True)
    for obsolete_name in ["bilstm_single_best.pt", "bilstm_direct5_best.pt"]:
        obsolete_path = legacy_models_dir / obsolete_name
        if obsolete_path.exists():
            obsolete_path.unlink()
    torch.save({"model_state_dict": lstm_mod.state_dict(), "arch": {"input_dim": 1, "hidden_dim": 32, "num_layers": 2, "dropout": 0.1, "horizon": 1, "lookback": L}}, legacy_models_dir / "lstm_single_best.pt")
    torch.save({"model_state_dict": cnn_mod.state_dict(), "arch": {"input_dim": 1, "channels": 32, "kernel_size": 3, "dropout": 0.1, "horizon": 1, "lookback": L}}, legacy_models_dir / "cnn_single_best.pt")

    # ==========================================
    # PART 2: WALK-FORWARD CV STRICTLY ON H=1, L=5 (CTR.VN)
    # ==========================================
    print(f"\n[PART 2] Running H=1 Expanding Window CV (main) & Fixed Rolling Window CV (rolling) for {TICKER} (L={L})...")
    exp_stages = [
        ("Fold 1", 0, 600, 600, 750),
        ("Fold 2", 0, 750, 750, 900),
        ("Fold 3", 0, 900, 900, n_dev),
        ("Holdout Test", 0, n_dev, n_dev, n),
    ]
    roll_stages = [
        ("Fold 1", 0, 600, 600, 750),
        ("Fold 2", 150, 750, 750, 900),
        ("Fold 3", 300, 900, 900, n_dev),
        ("Holdout Test", n_dev - 600, n_dev, n_dev, n),
    ]

    exp_cv_results, roll_cv_results = [], []
    exp_holdout_preds, roll_holdout_preds = {}, {}

    prev_states_exp = None
    for sname, s_tr, e_tr, s_ev, e_ev in exp_stages:
        rows, y_ev_real, preds, prev_states_exp, pack = eval_stage_models(c_vals, s_tr, e_tr, s_ev, e_ev, lookback=L, horizon=H, prev_states=prev_states_exp)
        stage_met_cold, stage_met_warm = {}, {}
        for strat, mname, met in rows:
            rec = {
                "Mã CP": TICKER, "Chiến Lược": strat, "Fold": sname, "Mô Hình": mname,
                "RMSE": round(met.rmse, 3), "MAE": round(met.mae, 3),
                "R2": round(met.r2, 3), "DA (%)": round(met.directional_accuracy, 2),
            }
            exp_cv_results.append(rec)
            if "Cold" in strat:
                stage_met_cold[mname] = rec
            else:
                stage_met_warm[mname] = rec
        if sname == "Holdout Test":
            exp_holdout_preds = {"y_real": y_ev_real, **preds}
            registry["expanding_th1_h1"] = save_artifact_bundle(
                "expanding_th1", 1, pack["lr_mod"], pack["tr_m"], pack["tr_s"], pack["arima_mod"], pack["lstm_cold"], pack["cnn_cold"], stage_met_cold, models_out
            )
            stage_met_warm["Linear Regression"] = stage_met_cold["Linear Regression"]
            stage_met_warm["ARIMA(5,1,0)"] = stage_met_cold["ARIMA(5,1,0)"]
            registry["expanding_th2_h1"] = save_artifact_bundle(
                "expanding_th2", 1, pack["lr_mod"], pack["tr_m"], pack["tr_s"], pack["arima_mod"], pack["lstm_warm"], pack["cnn_warm"], stage_met_warm, models_out
            )

    prev_states_roll = None
    for sname, s_tr, e_tr, s_ev, e_ev in roll_stages:
        rows, y_ev_real, preds, prev_states_roll, pack = eval_stage_models(c_vals, s_tr, e_tr, s_ev, e_ev, lookback=L, horizon=H, prev_states=prev_states_roll)
        stage_met_cold, stage_met_warm = {}, {}
        for strat, mname, met in rows:
            rec = {
                "Mã CP": TICKER, "Chiến Lược": strat, "Fold": sname, "Mô Hình": mname,
                "RMSE": round(met.rmse, 3), "MAE": round(met.mae, 3),
                "R2": round(met.r2, 3), "DA (%)": round(met.directional_accuracy, 2),
            }
            roll_cv_results.append(rec)
            if "Cold" in strat:
                stage_met_cold[mname] = rec
            else:
                stage_met_warm[mname] = rec
        if sname == "Holdout Test":
            roll_holdout_preds = {"y_real": y_ev_real, **preds}
            registry["rolling_th1_h1"] = save_artifact_bundle(
                "rolling_th1", 1, pack["lr_mod"], pack["tr_m"], pack["tr_s"], pack["arima_mod"], pack["lstm_cold"], pack["cnn_cold"], stage_met_cold, models_out
            )
            stage_met_warm["Linear Regression"] = stage_met_cold["Linear Regression"]
            stage_met_warm["ARIMA(5,1,0)"] = stage_met_cold["ARIMA(5,1,0)"]
            registry["rolling_th2_h1"] = save_artifact_bundle(
                "rolling_th2", 1, pack["lr_mod"], pack["tr_m"], pack["tr_s"], pack["arima_mod"], pack["lstm_warm"], pack["cnn_warm"], stage_met_warm, models_out
            )

    df_cv_exp = pd.DataFrame(exp_cv_results)
    df_cv_roll = pd.DataFrame(roll_cv_results)
    df_cv_exp.to_csv("outputs/published/h1_cv_expanding_results.csv", index=False)
    df_cv_roll.to_csv("outputs/published/rolling_cv_th1_th2_results.csv", index=False)

    # Save partial registry (will be extended by run_pure_multistep_experiments.py)
    reg_path = models_out / "registry.json"
    reg_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")

    # ==========================================
    # PLOTS FOR CTR.VN (L=5, H=1) — ZERO OVERLAP
    # ==========================================
    # PLOT 1: Single-Split Trajectories (CTR.VN last 80 test sessions)
    fig, ax = plt.subplots(figsize=(14, 5.6), dpi=180)
    y_sub = y_real[-80:]
    d_sub = test_dates[-80:]
    ax.plot(d_sub, y_sub, "k-", lw=2.3, label="Giá Thực Tế CTR.VN (Holdout Test)")
    ax.plot(d_sub, pred_lr[-80:], color="#2563eb", linestyle="--", alpha=0.85, lw=1.6, label=f"Linear Regression (MAE={m_lr.mae:,.0f})")
    ax.plot(d_sub, pred_arima[-80:], color="#64748b", linestyle=":", alpha=0.95, lw=1.8, label=f"ARIMA(5,1,0) (MAE={m_ar.mae:,.0f})")
    ax.plot(d_sub, pred_lstm[-80:], color="#16a34a", linestyle="-.", alpha=0.90, lw=1.7, label=f"LSTM (MAE={m_lstm.mae:,.0f})")
    ax.plot(d_sub, pred_cnn[-80:], color="#dc2626", linestyle="-", alpha=0.80, lw=1.5, label=f"1D-CNN (MAE={m_cnn.mae:,.0f})")
    ax.set_title("CTR.VN — Quỹ Đạo Dự Báo Đơn Bước H=1 (Lookback L=5, 80 Phiên Test Cuối)", fontsize=13.5, fontweight="bold", pad=28)
    ax.set_ylabel("Giá Đóng Cửa (VND)", fontsize=10.5)
    ax.set_xlabel("Ngày Giao Dịch (Holdout Test)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, fontsize=9, frameon=True)
    plt.savefig(plots_dir / "h1_single_step_trajectories.png", dpi=200, bbox_inches="tight")
    plt.close()

    # PLOT 2: Scatter Plot 1x4 Grid (CTR.VN x 4 Models)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.4), dpi=180)
    plt.subplots_adjust(wspace=0.28, top=0.78, bottom=0.15)
    fig.suptitle("CTR.VN — Ma Trận Phân Tán Giá Thực Tế vs Dự Báo Đơn Bước (L=5, H=1)", fontsize=14.5, fontweight="bold", y=0.96)
    col_colors = {"Linear Regression": "#2563eb", "ARIMA(5,1,0)": "#64748b", "LSTM": "#16a34a", "1D-CNN": "#dc2626"}
    pred_map = {"Linear Regression": pred_lr, "ARIMA(5,1,0)": pred_arima, "LSTM": pred_lstm, "1D-CNN": pred_cnn}

    for c_idx, m_name in enumerate(MODELS_LIST):
        ax = axes[c_idx]
        yp = pred_map[m_name]
        mc = calculate_metrics(y_real, yp, y_orig)
        ax.scatter(y_real, yp, alpha=0.45, color=col_colors[m_name], edgecolors="none", s=26, label="Điểm Dự Báo")
        mn, mx = min(y_real.min(), yp.min()), max(y_real.max(), yp.max())
        ax.plot([mn, mx], [mn, mx], "k--", lw=1.4, label="y = x (Lý Tưởng)")
        poly = np.polyfit(y_real, yp, 1)
        ax.plot([mn, mx], np.polyval(poly, [mn, mx]), color="#f59e0b", lw=1.8, label="Trend Fit")
        ax.set_title(f"{m_name}\nR² = {mc.r2:.3f} | RMSE = {mc.rmse:,.0f} VND", fontsize=11, fontweight="bold")
        ax.set_xlabel("Thực Tế (VND)", fontsize=9.5)
        ax.set_ylabel("Dự Báo (VND)" if c_idx == 0 else "", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        if c_idx == 0:
            ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    plt.savefig(plots_dir / "h1_scatter_actual_vs_predicted.png", dpi=200, bbox_inches="tight")
    plt.close()

    # PLOT 3: Residual Distribution (All 4 Models on CTR.VN H=1)
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=180)
    res_colors = {"Linear Regression": "#2563eb", "ARIMA(5,1,0)": "#64748b", "LSTM": "#16a34a", "1D-CNN": "#dc2626"}
    for m_name in MODELS_LIST:
        res_arr = y_real - pred_map[m_name]
        mae_v = np.mean(np.abs(res_arr))
        ax.hist(res_arr, bins=24, alpha=0.38, color=res_colors[m_name], label=f"{m_name} (MAE={mae_v:,.1f} VND)", density=True, edgecolor="white")
    ax.axvline(0, color="black", linestyle="--", lw=1.5, label="Điểm 0 (Không lệch)")
    ax.set_title("CTR.VN — Phân Phối Phần Dư Sai Số Thực Tế (e = Actual - Predicted) | L=5, H=1", fontsize=13.5, fontweight="bold", pad=12)
    ax.set_xlabel("Sai Số Phần Dư (VND)", fontsize=10.5)
    ax.set_ylabel("Mật Độ Xác Suất", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)
    plt.savefig(plots_dir / "h1_residual_distribution.png", dpi=200, bbox_inches="tight")
    plt.close()

    # PLOT 4 & 5: CLEAN 4x8 CV HEATMAPS WITH "N/A (OLS/Stat)" LAYOUT (USER PREFERRED LAYOUT)
    def plot_cv_heatmap(df_cv: pd.DataFrame, title_main: str, out_path: Path):
        col_specs = [
            ("TH1: Cold Start", "Fold 1", "Fold 1\n(Cold Start)"),
            ("TH1: Cold Start", "Fold 2", "Fold 2\n(Cold Start)"),
            ("TH1: Cold Start", "Fold 3", "Fold 3\n(Cold Start)"),
            ("TH1: Cold Start", "Holdout Test", "Holdout Test\n(Cold Start)"),
            ("TH2: Warm Start", "Fold 1", "Fold 1\n(Warm Start)"),
            ("TH2: Warm Start", "Fold 2", "Fold 2\n(Warm Start)"),
            ("TH2: Warm Start", "Fold 3", "Fold 3\n(Warm Start)"),
            ("TH2: Warm Start", "Holdout Test", "Holdout Test\n(Warm Start)"),
        ]
        fig, ax = plt.subplots(figsize=(15.5, 5.4), dpi=180)
        plt.subplots_adjust(top=0.80, bottom=0.18, left=0.14, right=0.88)

        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad(color="#f1f5f9")
        vmin_val = max(0.55, min(0.80, float(df_cv["R2"].min()) - 0.05))
        norm = mcolors.Normalize(vmin=vmin_val, vmax=1.0)

        mat = np.full((len(MODELS_LIST), len(col_specs)), np.nan)
        for r_i, mname in enumerate(MODELS_LIST):
            for c_i, (strat, fold, _) in enumerate(col_specs):
                sub = df_cv[(df_cv["Mô Hình"] == mname) & (df_cv["Chiến Lược"] == strat) & (df_cv["Fold"] == fold)]["R2"].values
                if len(sub) > 0:
                    mat[r_i, c_i] = sub[0]

        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")
        ax.axvline(3.5, color="#dc2626", lw=2.3, linestyle="--")

        for r_i in range(len(MODELS_LIST)):
            for c_i in range(len(col_specs)):
                v = mat[r_i, c_i]
                if np.isnan(v):
                    ax.text(c_i, r_i, "N/A\n(OLS/Stat)", ha="center", va="center", fontsize=9, color="#64748b", fontweight="medium")
                else:
                    txt_color = "white" if v >= (vmin_val + 1.0) * 0.52 else "#0f172a"
                    ax.text(c_i, r_i, f"{v:.3f}", ha="center", va="center", fontsize=11, fontweight="bold", color=txt_color)

        ax.set_yticks(range(len(MODELS_LIST)))
        ax.set_yticklabels(MODELS_LIST, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(col_specs)))
        ax.set_xticklabels([c[2] for c in col_specs], fontsize=9.5, fontweight="bold")
        ax.set_title(title_main, fontsize=13.5, fontweight="bold", pad=16)

        cax = fig.add_axes([0.90, 0.18, 0.018, 0.62])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Hệ Số Xác Định R² (Càng cao càng tốt)", fontsize=10.5, fontweight="bold")
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()

    plot_cv_heatmap(
        df_cv_exp,
        "CTR.VN (L=5, H=1) — Ma Trận Nhiệt R² Expanding Window CV (Branch main | Trái: TH1 Cold | Phải: TH2 Warm)",
        plots_dir / "h1_cv_heatmap_summary.png",
    )
    plot_cv_heatmap(
        df_cv_roll,
        "CTR.VN (L=5, H=1) — Ma Trận Nhiệt R² Fixed Rolling Window CV (Branch rolling | Trái: TH1 Cold | Phải: TH2 Warm)",
        plots_dir / "rolling_cv_heatmap_summary.png",
    )

    # PLOT 6 & 7: TH1 vs TH2 Bar Comparisons (1x2 clean layout for CTR.VN)
    def plot_th1_vs_th2_bars(df_cv: pd.DataFrame, title_main: str, out_path: Path):
        stages = ["Fold 1", "Fold 2", "Fold 3", "Holdout Test"]
        fig, (ax_r2, ax_mae) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=180)
        plt.subplots_adjust(wspace=0.22, top=0.77, bottom=0.14)
        fig.suptitle(title_main, fontsize=14, fontweight="bold", y=0.96)

        series_specs = [
            ("TH1: Cold Start", "Linear Regression", "LR (TH1 Cold)", "#64748b"),
            ("TH1: Cold Start", "ARIMA(5,1,0)", "ARIMA (TH1 Cold)", "#0284c7"),
            ("TH1: Cold Start", "LSTM", "LSTM (TH1 Cold)", "#16a34a"),
            ("TH2: Warm Start", "LSTM", "LSTM (TH2 Warm)", "#15803d"),
            ("TH1: Cold Start", "1D-CNN", "1D-CNN (TH1 Cold)", "#f59e0b"),
            ("TH2: Warm Start", "1D-CNN", "1D-CNN (TH2 Warm)", "#dc2626"),
        ]
        x = np.arange(len(stages))
        width = 0.13

        r2_all = []
        for s_idx, (strat, mname, label, color) in enumerate(series_specs):
            offset = (s_idx - (len(series_specs) - 1) / 2.0) * width
            r2_v, mae_v = [], []
            for st in stages:
                sub = df_cv[(df_cv["Chiến Lược"] == strat) & (df_cv["Mô Hình"] == mname) & (df_cv["Fold"] == st)]
                r2_v.append(float(sub["R2"].values[0]))
                mae_v.append(float(sub["MAE"].values[0]))
            r2_all.extend(r2_v)
            hatch = "//" if "Warm" in strat else None
            ax_r2.bar(x + offset, r2_v, width, label=label, color=color, alpha=0.88, hatch=hatch, edgecolor="white")
            ax_mae.bar(x + offset, mae_v, width, color=color, alpha=0.88, hatch=hatch, edgecolor="white")

        ax_r2.set_ylim(min(0.65, min(r2_all) - 0.05), 1.03)
        ax_r2.set_title("CTR.VN — Hệ Số R² Qua Các Giai Đoạn (Cao hơn là tốt hơn)", fontsize=11.5, fontweight="bold")
        ax_r2.set_ylabel("Hệ Số R²", fontsize=10)
        ax_r2.set_xticks(x)
        ax_r2.set_xticklabels(stages, fontweight="bold")
        ax_r2.grid(True, linestyle="--", alpha=0.4, axis="y")

        ax_mae.set_title("CTR.VN — Sai Số Tuyệt Đối MAE (VND) (Thấp hơn là tốt hơn)", fontsize=11.5, fontweight="bold")
        ax_mae.set_ylabel("MAE (VND)", fontsize=10)
        ax_mae.set_xticks(x)
        ax_mae.set_xticklabels(stages, fontweight="bold")
        ax_mae.grid(True, linestyle="--", alpha=0.4, axis="y")

        handles, labels = ax_r2.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=6, fontsize=9, frameon=True)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()

    plot_th1_vs_th2_bars(
        df_cv_exp,
        "CTR.VN (L=5, H=1) — Đối Chiếu TH1 Cold vs TH2 Warm | Expanding Window CV (Branch main)",
        plots_dir / "expanding_cv_th1_vs_th2_comparison.png",
    )
    plot_th1_vs_th2_bars(
        df_cv_roll,
        "CTR.VN (L=5, H=1) — Đối Chiếu TH1 Cold vs TH2 Warm | Fixed Rolling Window CV (Branch rolling)",
        plots_dir / "rolling_cv_th1_vs_th2_comparison.png",
    )

    # PLOT 8 & 9: Holdout Test Trajectories
    def plot_holdout_trajectories(traj_dict: dict, title_main: str, out_path: Path):
        fig, ax = plt.subplots(figsize=(14.5, 5.6), dpi=180)
        y_sub = traj_dict["y_real"][-80:]
        d_sub = test_dates[-80:]
        ax.plot(d_sub, y_sub, "k-", lw=2.3, label="Giá Thực Tế (Holdout Test)")
        ax.plot(d_sub, traj_dict["Linear Regression (Cold)"][-80:], color="#64748b", linestyle="--", alpha=0.85, label="Linear Reg (Cold)")
        ax.plot(d_sub, traj_dict["ARIMA(5,1,0) (Cold)"][-80:], color="#0284c7", linestyle=":", lw=1.9, alpha=0.95, label="ARIMA(5,1,0)")
        ax.plot(d_sub, traj_dict["LSTM (TH1: Cold)"][-80:], color="#16a34a", linestyle="-.", lw=1.6, alpha=0.85, label="LSTM (TH1 Cold)")
        ax.plot(d_sub, traj_dict["LSTM (TH2: Warm)"][-80:], color="#15803d", linestyle="-", lw=1.7, alpha=0.88, label="LSTM (TH2 Warm)")
        ax.plot(d_sub, traj_dict["1D-CNN (TH2: Warm)"][-80:], color="#dc2626", linestyle="-", lw=1.5, alpha=0.80, label="1D-CNN (TH2 Warm)")
        ax.set_title(title_main, fontsize=13.5, fontweight="bold", pad=28)
        ax.set_ylabel("Giá Đóng Cửa (VND)", fontsize=10.5)
        ax.set_xlabel("Ngày Giao Dịch (Common Pure Holdout Test — 80 Phiên Cuối)", fontsize=10.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, fontsize=9, frameon=True)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()

    plot_holdout_trajectories(
        exp_holdout_preds,
        "CTR.VN (L=5, H=1) — Quỹ Đạo Holdout Test Từ Expanding Window CV (Branch main)",
        plots_dir / "expanding_cv_holdout_trajectories.png",
    )
    plot_holdout_trajectories(
        roll_holdout_preds,
        "CTR.VN (L=5, H=1) — Quỹ Đạo Holdout Test Từ Fixed Rolling Window CV (Branch rolling)",
        plots_dir / "rolling_cv_holdout_trajectories.png",
    )

    print("ALL CTR.VN (L=5, H=1) EXPERIMENTS, CHECKPOINTS & PLOTS COMPLETED CLEANLY!")


if __name__ == "__main__":
    main()
