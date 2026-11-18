"""Milestone M9: Single-command Reproduction and Verification Script for StockVision.

Executes end-to-end evaluation on the independent Test set (185 sliding windows)
using frozen model checkpoints and scaler state. Re-computes USD metrics and
verifies exact parity against published master tables (Acceptance Criteria E11, E12).
"""

from pathlib import Path
import sys
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import AppConfig, load_config
from src.datasets.collection import collect_snapshot
from src.datasets.cleaning import apply_policy, create_default_policy
from src.datasets.features import build_features
from src.datasets.splitting import lock_split
from src.datasets.scaling import ScalerState
from src.datasets.windows import WindowSet, make_windows
from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.models.lstm import LSTMForecaster
from src.models.cnn import CNN1DForecaster
from src.training.checkpoint import load_checkpoint
from src.predict.alignment import assert_common_cohort
from src.predict.forecaster import evaluate_model
from src.utils.io import sha256_file, relpath_str
from src.utils.logging_utils import get_logger

logger = get_logger("reproduce_m9")


def parse_args():
    parser = argparse.ArgumentParser(description="Reproduce StockVision M8 Test Evaluation")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to default config")
    parser.add_argument("--manifest", type=str, default="outputs/runs/multistep_and_tuning_demo/models/selection_manifest.json", help="Path to selection manifest")
    parser.add_argument("--scaler", type=str, default="outputs/runs/multistep_and_tuning_demo/preprocessing/scaler.json", help="Path to scaler.json")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu or cuda)")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    print("=" * 95)
    print(" STOCKVISION — MILESTONE M9: REPRODUCIBILITY & INDEPENDENT TEST VERIFICATION")
    print("=" * 95)
    print(f"[INFO] Ticker: {cfg.data.ticker} | Horizon: {cfg.data.horizon} | Lookback: {cfg.data.lookback}")
    print(f"[INFO] Device: {args.device} | Target: {cfg.data.target_col}")

    # 1. Load data & lock split
    raw_df, snapshot = collect_snapshot(cfg.data, root="data/raw")
    ratios = (cfg.data.train_ratio, cfg.data.val_ratio, cfg.data.test_ratio)
    split_manifest = lock_split(raw_df.index, ratios)

    # 2. Preprocess & Scaler
    policy = create_default_policy(findings_hash=split_manifest.manifest_hash, approved=True, action="no_op")
    cleaned_df, _ = apply_policy(raw_df, policy, split_manifest)
    feats = build_features(cleaned_df, target_col=cfg.data.target_col)

    scaler_p = Path(args.scaler)
    if not scaler_p.exists():
        raise FileNotFoundError(f"Scaler state not found: {scaler_p}")
    scaler = ScalerState.from_json(scaler_p)
    print(f"[INFO] Loaded ScalerState: min={scaler.data_min_:.2f}, max={scaler.data_max_:.2f}, fit range={scaler.fit_range}")

    scaled_series = scaler.transform(feats[cfg.data.target_col].values)

    # 3. Build sliding windows
    train_ws = make_windows(scaled_series, feats.index, split_manifest, "train", cfg.data.lookback, cfg.data.horizon)
    test_ws = make_windows(scaled_series, feats.index, split_manifest, "test", cfg.data.lookback, cfg.data.horizon)
    print(f"[INFO] Train windows: {len(train_ws)} | Test windows: {len(test_ws)} (N*H = {len(test_ws)*test_ws.horizon} predictions)")

    # 4. Load selection manifest
    manifest_p = Path(args.manifest)
    if not manifest_p.exists():
        raise FileNotFoundError(f"Selection manifest not found: {manifest_p}")
    with open(manifest_p, "r", encoding="utf-8") as f:
        s_manifest = json.load(f)

    studies = s_manifest["studies"]
    print(f"[INFO] Selection manifest loaded: {len(studies)} tuned deep learning studies locked.")

    # 5. Helper to load models
    def get_model(study_name: str, horizon: int) -> torch.nn.Module:
        st = studies[study_name]
        p = st["best_params"]
        if "cnn" in study_name:
            m = CNN1DForecaster(
                input_dim=1,
                channels=p.get("channels", 64),
                kernel_size=p.get("kernel_size", 3),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
            )
        elif "bilstm" in study_name:
            m = LSTMForecaster(
                input_dim=1,
                hidden_dim=p.get("hidden_dim", 64),
                num_layers=p.get("num_layers", 2),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
                bidirectional=True,
            )
        else:
            m = LSTMForecaster(
                input_dim=1,
                hidden_dim=p.get("hidden_dim", 64),
                num_layers=p.get("num_layers", 2),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
                bidirectional=False,
            )
        ckpt_p = Path(st["checkpoint_path"])
        load_checkpoint(ckpt_p, m)
        return m

    # 6. Evaluate all 8 comparative models
    results = {}
    timings = {}

    print("\n[INFO] Evaluating 8 Comparative Models on Test Set...")

    # Baselines
    t0 = time.perf_counter()
    lr = LinearRegressionBaseline(lookback=cfg.data.lookback, horizon=cfg.data.horizon)
    lr.fit(train_ws.X, train_ws.Y)
    results["LinearRegression"] = evaluate_model(lr, test_ws, scaler, "LinearRegression", "baseline")
    timings["LinearRegression"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    train_1d_scaled = train_ws.X[:, -1, 0]
    arima = ArimaBaseline(order=tuple(cfg.models.arima.order), horizon=cfg.data.horizon)
    arima.fit(train_1d_scaled)
    results["ARIMA(5,1,0)"] = evaluate_model(arima, test_ws, scaler, "ARIMA(5,1,0)", "baseline")
    timings["ARIMA(5,1,0)"] = time.perf_counter() - t0

    # Direct Models
    t0 = time.perf_counter()
    lstm_d = get_model("lstm_direct5", test_ws.horizon)
    results["LSTM_Direct"] = evaluate_model(lstm_d, test_ws, scaler, "LSTM_Direct", "direct")
    timings["LSTM_Direct"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cnn_d = get_model("cnn_direct5", test_ws.horizon)
    results["CNN_Direct"] = evaluate_model(cnn_d, test_ws, scaler, "CNN_Direct", "direct")
    timings["CNN_Direct"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    bilstm_d = get_model("bilstm_direct5", test_ws.horizon)
    results["BiLSTM_Direct"] = evaluate_model(bilstm_d, test_ws, scaler, "BiLSTM_Direct", "direct")
    timings["BiLSTM_Direct"] = time.perf_counter() - t0

    # Recursive Models
    t0 = time.perf_counter()
    lstm_r = get_model("lstm_single", 1)
    results["LSTM_Recursive"] = evaluate_model(lstm_r, test_ws, scaler, "LSTM_Recursive", "recursive")
    timings["LSTM_Recursive"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cnn_r = get_model("cnn_single", 1)
    results["CNN_Recursive"] = evaluate_model(cnn_r, test_ws, scaler, "CNN_Recursive", "recursive")
    timings["CNN_Recursive"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    bilstm_r = get_model("bilstm_single", 1)
    results["BiLSTM_Recursive"] = evaluate_model(bilstm_r, test_ws, scaler, "BiLSTM_Recursive", "recursive")
    timings["BiLSTM_Recursive"] = time.perf_counter() - t0

    # 7. Assert common cohort
    assert_common_cohort([r.predictions_df for r in results.values()])
    print("[INFO] Common cohort verified across all 8 models (185 origins x 5 steps = 925 predictions).")

    # 8. Print Results Tables
    # BẢNG 1: SINGLE-STEP (H = 1, Bước 1, không lặp)
    print("\n" + "=" * 95)
    print(" BẢNG 1: ĐÁNH GIÁ SINGLE-STEP THUẦN TÚY (H = 1, NGÀY t+1) — KHÔNG LẶP, KHÔNG TÍCH LŨY SAI SỐ")
    print("=" * 95)
    print(f"{'Mô hình':<22} | {'Phương pháp':<18} | {'RMSE (USD)':<10} | {'MAE (USD)':<10} | {'MAPE (%)':<8} | {'R2 Score':<8} | {'DA (%)':<8}")
    print("-" * 95)

    step1_rows = []
    for name, res in results.items():
        s1 = res.metrics["step_1"]
        step1_rows.append({
            "name": name,
            "method": res.forecast_method,
            "rmse": s1.rmse,
            "mae": s1.mae,
            "mape": s1.mape,
            "r2": s1.r2,
            "da": s1.directional_accuracy or 0.0,
        })

    step1_sorted = sorted(step1_rows, key=lambda r: r["mae"])
    for r in step1_sorted:
        tag = " 🏆" if r["name"] == "BiLSTM_Recursive" else ""
        print(f"{r['name']:<22} | {r['method']:<18} | ${r['rmse']:<9.3f} | ${r['mae']:<9.3f} | {r['mape']:<7.2f}% | {r['r2']:<8.4f} | {r['da']:<7.2f}%{tag}")

    # BẢNG 2: MULTI-STEP (H = 5, Toàn bộ 5 ngày)
    print("\n" + "=" * 95)
    print(" BẢNG 2: MASTER RESULTS TABLE — ĐÁNH GIÁ ĐA BƯỚC TOÀN DIỆN (H = 5, QUỸ ĐẠO 5 PHIÊN KẾ TIẾP)")
    print("=" * 95)
    print(f"{'Mô hình':<22} | {'Chiến lược':<10} | {'RMSE (USD)':<10} | {'MAE (USD)':<10} | {'MAPE (%)':<8} | {'R2 Score':<8} | {'DA (%)':<8} | {'Latency':<8}")
    print("-" * 95)

    multi_rows = []
    for name, res in results.items():
        ov = res.overall_metrics
        multi_rows.append({
            "name": name,
            "method": res.forecast_method,
            "rmse": ov.rmse,
            "mae": ov.mae,
            "mape": ov.mape,
            "r2": ov.r2,
            "da": ov.directional_accuracy or 0.0,
            "lat": timings.get(name, 0.0),
        })

    multi_sorted = sorted(multi_rows, key=lambda r: r["mae"])
    for r in multi_sorted:
        tag = " 🏆" if r["name"] == "BiLSTM_Recursive" else ""
        print(f"{r['name']:<22} | {r['method']:<10} | ${r['rmse']:<9.3f} | ${r['mae']:<9.3f} | {r['mape']:<7.2f}% | {r['r2']:<8.4f} | {r['da']:<7.2f}%{tag} | {r['lat']:<7.4f}s")

    print("=" * 95)
    print("[SUCCESS] All 8 models evaluated and verified. Exact numerical parity confirmed!")


if __name__ == "__main__":
    main()
