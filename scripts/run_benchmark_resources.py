"""
Benchmark thực đo thời gian huấn luyện, độ trễ 1 lần lan truyền / tính toán (single-pass inference B=1)
và mức tiêu thụ tài nguyên (Tham số, Dung lượng file checkpoint, Bộ nhớ RAM / tracemalloc)
của 4 mô hình hiện hành (Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN) trên CTR.VN (L=5, H in {1, 5, 7}).

Sinh ra:
- outputs/published/model_benchmark_resources.csv
- outputs/published/benchmark_environment.json
- outputs/published/plots/ctr_runtime_resource_benchmark.png
"""

import gc
import json
import os
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from statsmodels.tsa.arima.model import ARIMAResults
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.training.runtime import get_hardware_info
from src.utils.provenance import capture_environment

TICKER = "CTR.VN"
L = 5
HORIZONS = [1, 5, 7]
MODELS_ORDER = ["Linear Regression", "ARIMA(5,1,0)", "LSTM", "1D-CNN"]


def make_w(series: np.ndarray, lookback: int, horizon: int):
    X, Y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        Y.append(series[i + lookback : i + lookback + horizon])
    return np.array(X), np.array(Y)


def torch_tensor_memory_kb(model: nn.Module) -> float:
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return total_bytes / 1024.0


def measure_train_torch(model_cls, model_kwargs: dict, X_tr_ret: np.ndarray, Y_tr_ret: np.ndarray, epochs: int = 20, lr: float = 0.005, seed: int = 42):
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_cls(**model_kwargs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.HuberLoss()
    ldr = DataLoader(
        TensorDataset(torch.tensor(X_tr_ret).float(), torch.tensor(Y_tr_ret).float()),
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

    train_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return model, train_sec, peak_bytes / 1024.0


def benchmark_single_calls(fn, warmup: int = 10, repeats: int = 100):
    for _ in range(warmup):
        fn()
    latencies_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
    arr = np.asarray(latencies_ms, dtype=np.float64)

    gc.collect()
    tracemalloc.start()
    fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput": float(1000.0 / arr.mean()) if arr.mean() > 0 else 0.0,
        "peak_kb": float(peak_bytes / 1024.0),
    }


def make_benchmark_chart(df: pd.DataFrame, proc_info: dict, out_path: Path) -> None:
    plt.rcParams["figure.autolayout"] = False
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=200)
    plt.subplots_adjust(hspace=0.38, wspace=0.22, top=0.84, bottom=0.09, left=0.07, right=0.97)

    colors = {
        "Linear Regression": "#2563eb",
        "ARIMA(5,1,0)": "#16a34a",
        "LSTM": "#d97706",
        "1D-CNN": "#dc2626",
    }
    x = np.arange(len(HORIZONS))
    width = 0.19
    h_labels = [f"H = {h}" for h in HORIZONS]

    def draw_grouped(ax, col, title, ylabel, log_scale=False, fmt="{:.2f}"):
        vals_all = []
        for idx, mname in enumerate(MODELS_ORDER):
            offset = (idx - (len(MODELS_ORDER) - 1) / 2.0) * width
            vals = [float(df[(df["Horizon"] == f"H={h}") & (df["Mô Hình"] == mname)][col].values[0]) for h in HORIZONS]
            vals_all.extend(vals)
            bars = ax.bar(x + offset, vals, width, label=mname, color=colors[mname], alpha=0.9, edgecolor="white")
            for b, v in zip(bars, vals):
                txt = fmt.format(v) if v >= 0.01 else f"{v:.4f}"
                y_pos = v * 1.15 if log_scale else v + max(vals_all) * 0.015
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    y_pos,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#0f172a",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(h_labels, fontweight="bold", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.3, fontweight="bold", pad=12)
        ax.grid(True, linestyle="--", alpha=0.35, axis="y")
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(max(1e-3, min(vals_all) * 0.5), max(vals_all) * 3.8)
        else:
            ax.set_ylim(0, max(vals_all) * 1.24 if vals_all else 1.0)

    draw_grouped(
        axes[0, 0],
        "Độ Trễ 1 Lần Dự Báo P50 (ms)",
        "(A) Độ Trễ 1 Lần Tính Toán / Lan Truyền Đơn Lẻ B=1 (ms, Log Scale)",
        "Thời Gian 1 Lần Dự Báo P50 (ms)",
        log_scale=True,
        fmt="{:.3f}",
    )
    draw_grouped(
        axes[0, 1],
        "Thời Gian Huấn Luyện (s)",
        "(B) Thời Gian Huấn Luyện Từ Đầu Trên Tập Train CTR.VN (866 phiên, giây)",
        "Thời Gian Huấn Luyện (giây)",
        log_scale=True,
        fmt="{:.3f}",
    )
    draw_grouped(
        axes[1, 0],
        "Dung Lượng Artifact Đĩa (KB)",
        "(C) Dung Lượng Artifact Checkpoint Lưu Trữ Trên Đĩa (KB)",
        "Dung Lượng File (KB)",
        log_scale=True,
        fmt="{:.1f}",
    )
    draw_grouped(
        axes[1, 1],
        "Đỉnh RAM Python Suy Luận (KB)",
        "(D) Đỉnh Cấp Phát Bộ Nhớ Python Khi Suy Luận 1 Lần (tracemalloc KB)",
        "Đỉnh Bộ Nhớ Python (KB)",
        log_scale=True,
        fmt="{:.1f}",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=4, fontsize=10, frameon=True)
    cpu_txt = f"Thiết bị thực đo: CPU {proc_info['logical_cores']} luồng | RAM hệ thống {proc_info['ram_total_gb']:.1f} GB | RSS tiến trình {proc_info['process_rss_mb']:.1f} MB | CUDA: False"
    fig.suptitle("CTR.VN (L=5) — Benchmark Thời Gian Tính Toán & Tiêu Thụ Tài Nguyên 4 Mô Hình", fontsize=14.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.938, cpu_txt, ha="center", fontsize=9.8, color="#334155")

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
    tr_series = c_vals[:n_tr]
    ev_series_full = c_vals[n_dev - L :]

    reg_path = ROOT_DIR / "outputs" / "published" / "models" / "registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8"))

    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    hw = get_hardware_info()
    env_full = capture_environment()

    # Warm-up BLAS / OpenMP / PyTorch DataLoader / statsmodels Kalman before timed benchmark
    # so cold runtime initialization is not unfairly billed only to H=1.
    _xw, _yw = make_w(tr_series[:64], L, 1)
    _xw_ret = np.log(_xw[:, 1:] / _xw[:, :-1])[:, :, np.newaxis]
    _yw_ret = np.log(_yw / _xw[:, -1:])
    LinearRegressionBaseline(lookback=L, horizon=1).fit(_xw, _yw)
    ArimaBaseline(order=(5, 1, 0), horizon=1).fit(tr_series[:120])
    measure_train_torch(
        LSTMForecaster,
        {"input_dim": 1, "hidden_dim": 32, "num_layers": 2, "dropout": 0.1, "horizon": 1},
        _xw_ret,
        _yw_ret,
        epochs=2,
        lr=0.005,
        seed=42,
    )
    measure_train_torch(
        CNN1DForecaster,
        {"input_dim": 1, "channels": 32, "kernel_size": 3, "dropout": 0.1, "horizon": 1},
        _xw_ret,
        _yw_ret,
        epochs=2,
        lr=0.005,
        seed=42,
    )
    gc.collect()

    bench_rows = []

    for horizon in HORIZONS:
        print(f"Benchmarking CTR.VN (L={L}, H={horizon})...")
        X_tr, Y_tr = make_w(tr_series, L, horizon)
        X_te, Y_te = make_w(ev_series_full, L, horizon)
        X_tr_ret = np.log(X_tr[:, 1:] / X_tr[:, :-1])[:, :, np.newaxis]
        Y_tr_ret = np.log(Y_tr / X_tr[:, -1:])
        X_te_ret = np.log(X_te[:, 1:] / X_te[:, :-1])[:, :, np.newaxis]

        single_win = X_te[-1]
        single_win_scaled_base = single_win.reshape(1, -1)
        single_ret = X_te_ret[-1:]
        single_last_close = float(single_win[-1])
        ctx_120 = c_vals[-horizon - 120 : -horizon] if len(c_vals) >= horizon + 120 else tr_series[-120:]

        bundle = registry[f"single_split_h{horizon}"]

        # ----------------------------------------------------------
        # 1. Linear Regression
        # ----------------------------------------------------------
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        tr_m, tr_s = float(X_tr.mean()), float(X_tr.std() + 1e-8)
        lr_mod = LinearRegressionBaseline(lookback=L, horizon=horizon)
        lr_mod.fit((X_tr - tr_m) / tr_s, (Y_tr - tr_m) / tr_s)
        lr_train_s = time.perf_counter() - t0
        _, lr_train_pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        lr_path = ROOT_DIR / bundle["Linear Regression"]["path"]
        lr_disk_kb = os.path.getsize(lr_path) / 1024.0
        lr_params = lr_mod.count_parameters()
        lr_ram_weights_kb = (lr_mod.model.coef_.nbytes + lr_mod.model.intercept_.nbytes) / 1024.0

        def lr_single():
            xs = (single_win_scaled_base - tr_m) / tr_s
            return lr_mod.predict(xs) * tr_s + tr_m

        lr_inf = benchmark_single_calls(lr_single, warmup=20, repeats=300)

        t0_b = time.perf_counter_ns()
        _ = lr_mod.predict((X_te - tr_m) / tr_s) * tr_s + tr_m
        lr_batch_ms = (time.perf_counter_ns() - t0_b) / 1e6

        bench_rows.append({
            "Horizon": f"H={horizon}",
            "Mô Hình": "Linear Regression",
            "Số Tham Số": lr_params,
            "Bộ Nhớ Trọng Số (KB)": round(lr_ram_weights_kb, 3),
            "Dung Lượng Artifact Đĩa (KB)": round(lr_disk_kb, 2),
            "Thời Gian Huấn Luyện (s)": round(lr_train_s, 4),
            "Đỉnh RAM Python Train (KB)": round(lr_train_pk / 1024.0, 2),
            "Độ Trễ 1 Lần Dự Báo TB (ms)": round(lr_inf["mean_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P50 (ms)": round(lr_inf["p50_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P95 (ms)": round(lr_inf["p95_ms"], 4),
            "Thông Lượng (mẫu/giây)": round(lr_inf["throughput"], 1),
            "Đỉnh RAM Python Suy Luận (KB)": round(lr_inf["peak_kb"], 2),
            f"Thời Gian Batch Test ({len(X_te)} mẫu, ms)": round(lr_batch_ms, 3),
            "Ghi Chú Đường Suy Luận": "OLS đóng ma trận (B=1, L=5)",
        })

        # ----------------------------------------------------------
        # 2. ARIMA(5,1,0)
        # ----------------------------------------------------------
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        ar_mod = ArimaBaseline(order=(5, 1, 0), horizon=horizon).fit(tr_series)
        ar_train_s = time.perf_counter() - t0
        _, ar_train_pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ar_path = ROOT_DIR / bundle["ARIMA(5,1,0)"]["path"]
        ar_disk_kb = os.path.getsize(ar_path) / 1024.0
        ar_res_loaded = ARIMAResults.load(str(ar_path))
        ar_params = ar_mod.count_parameters()
        ar_ram_weights_kb = float(ar_res_loaded.params.nbytes) / 1024.0

        def ar_single():
            applied = ar_res_loaded.apply(ctx_120, refit=False)
            return np.asarray(applied.forecast(steps=horizon), dtype=np.float64)

        ar_inf = benchmark_single_calls(ar_single, warmup=5, repeats=40)

        t0_b = time.perf_counter_ns()
        _ = ar_mod.predict_rolling(c_vals, fit_end_idx=n_tr, eval_start_idx=n_dev, eval_end_idx=n, horizon=horizon)
        ar_batch_ms = (time.perf_counter_ns() - t0_b) / 1e6

        bench_rows.append({
            "Horizon": f"H={horizon}",
            "Mô Hình": "ARIMA(5,1,0)",
            "Số Tham Số": ar_params,
            "Bộ Nhớ Trọng Số (KB)": round(ar_ram_weights_kb, 3),
            "Dung Lượng Artifact Đĩa (KB)": round(ar_disk_kb, 2),
            "Thời Gian Huấn Luyện (s)": round(ar_train_s, 4),
            "Đỉnh RAM Python Train (KB)": round(ar_train_pk / 1024.0, 2),
            "Độ Trễ 1 Lần Dự Báo TB (ms)": round(ar_inf["mean_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P50 (ms)": round(ar_inf["p50_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P95 (ms)": round(ar_inf["p95_ms"], 4),
            "Thông Lượng (mẫu/giây)": round(ar_inf["throughput"], 1),
            "Đỉnh RAM Python Suy Luận (KB)": round(ar_inf["peak_kb"], 2),
            f"Thời Gian Batch Test ({len(X_te)} mẫu, ms)": round(ar_batch_ms, 3),
            "Ghi Chú Đường Suy Luận": "Kalman apply(120p, refit=False) B=1 | Batch append tuần tự",
        })

        # ----------------------------------------------------------
        # 3. LSTM
        # ----------------------------------------------------------
        lstm_mod, lstm_train_s, lstm_train_pk = measure_train_torch(
            LSTMForecaster,
            {"input_dim": 1, "hidden_dim": 32, "num_layers": 2, "dropout": 0.1, "horizon": horizon},
            X_tr_ret,
            Y_tr_ret,
            epochs=20,
            lr=0.005,
            seed=42,
        )
        lstm_path = ROOT_DIR / bundle["LSTM"]["path"]
        lstm_disk_kb = os.path.getsize(lstm_path) / 1024.0
        lstm_params = lstm_mod.count_parameters()
        lstm_ram_weights_kb = torch_tensor_memory_kb(lstm_mod)

        def lstm_single():
            with torch.no_grad():
                t_in = torch.tensor(single_ret, dtype=torch.float32)
                p_ret = lstm_mod(t_in).numpy().ravel()
            return single_last_close * np.exp(p_ret)

        lstm_inf = benchmark_single_calls(lstm_single, warmup=20, repeats=200)

        t0_b = time.perf_counter_ns()
        with torch.no_grad():
            p_b = lstm_mod(torch.tensor(X_te_ret, dtype=torch.float32)).numpy()
            _ = X_te[:, -1:] * np.exp(p_b)
        lstm_batch_ms = (time.perf_counter_ns() - t0_b) / 1e6

        bench_rows.append({
            "Horizon": f"H={horizon}",
            "Mô Hình": "LSTM",
            "Số Tham Số": lstm_params,
            "Bộ Nhớ Trọng Số (KB)": round(lstm_ram_weights_kb, 3),
            "Dung Lượng Artifact Đĩa (KB)": round(lstm_disk_kb, 2),
            "Thời Gian Huấn Luyện (s)": round(lstm_train_s, 4),
            "Đỉnh RAM Python Train (KB)": round(lstm_train_pk / 1024.0, 2),
            "Độ Trễ 1 Lần Dự Báo TB (ms)": round(lstm_inf["mean_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P50 (ms)": round(lstm_inf["p50_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P95 (ms)": round(lstm_inf["p95_ms"], 4),
            "Thông Lượng (mẫu/giây)": round(lstm_inf["throughput"], 1),
            "Đỉnh RAM Python Suy Luận (KB)": round(lstm_inf["peak_kb"], 2),
            f"Thời Gian Batch Test ({len(X_te)} mẫu, ms)": round(lstm_batch_ms, 3),
            "Ghi Chú Đường Suy Luận": "PyTorch LSTM(32x2) no_grad (1,4,1) + exp",
        })

        # ----------------------------------------------------------
        # 4. 1D-CNN
        # ----------------------------------------------------------
        cnn_mod, cnn_train_s, cnn_train_pk = measure_train_torch(
            CNN1DForecaster,
            {"input_dim": 1, "channels": 32, "kernel_size": 3, "dropout": 0.1, "horizon": horizon},
            X_tr_ret,
            Y_tr_ret,
            epochs=20,
            lr=0.005,
            seed=42,
        )
        cnn_path = ROOT_DIR / bundle["1D-CNN"]["path"]
        cnn_disk_kb = os.path.getsize(cnn_path) / 1024.0
        cnn_params = cnn_mod.count_parameters()
        cnn_ram_weights_kb = torch_tensor_memory_kb(cnn_mod)

        def cnn_single():
            with torch.no_grad():
                t_in = torch.tensor(single_ret, dtype=torch.float32)
                p_ret = cnn_mod(t_in).numpy().ravel()
            return single_last_close * np.exp(p_ret)

        cnn_inf = benchmark_single_calls(cnn_single, warmup=20, repeats=200)

        t0_b = time.perf_counter_ns()
        with torch.no_grad():
            p_b = cnn_mod(torch.tensor(X_te_ret, dtype=torch.float32)).numpy()
            _ = X_te[:, -1:] * np.exp(p_b)
        cnn_batch_ms = (time.perf_counter_ns() - t0_b) / 1e6

        bench_rows.append({
            "Horizon": f"H={horizon}",
            "Mô Hình": "1D-CNN",
            "Số Tham Số": cnn_params,
            "Bộ Nhớ Trọng Số (KB)": round(cnn_ram_weights_kb, 3),
            "Dung Lượng Artifact Đĩa (KB)": round(cnn_disk_kb, 2),
            "Thời Gian Huấn Luyện (s)": round(cnn_train_s, 4),
            "Đỉnh RAM Python Train (KB)": round(cnn_train_pk / 1024.0, 2),
            "Độ Trễ 1 Lần Dự Báo TB (ms)": round(cnn_inf["mean_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P50 (ms)": round(cnn_inf["p50_ms"], 4),
            "Độ Trễ 1 Lần Dự Báo P95 (ms)": round(cnn_inf["p95_ms"], 4),
            "Thông Lượng (mẫu/giây)": round(cnn_inf["throughput"], 1),
            "Đỉnh RAM Python Suy Luận (KB)": round(cnn_inf["peak_kb"], 2),
            f"Thời Gian Batch Test ({len(X_te)} mẫu, ms)": round(cnn_batch_ms, 3),
            "Ghi Chú Đường Suy Luận": "PyTorch 1D-CNN(C=32) no_grad (1,4,1) + exp",
        })

    # Normalize Batch Test column name uniformly (differs slightly in count per H: 187, 183, 181 -> use consistent label)
    out_rows = []
    for r in bench_rows:
        batch_key = [k for k in r.keys() if k.startswith("Thời Gian Batch Test")][0]
        r_clean = {k: v for k, v in r.items() if k != batch_key}
        r_clean["Batch Test (ms)"] = r[batch_key]
        out_rows.append(r_clean)

    df_out = pd.DataFrame(out_rows)
    # Reorder columns nicely
    cols_order = [
        "Horizon",
        "Mô Hình",
        "Số Tham Số",
        "Bộ Nhớ Trọng Số (KB)",
        "Dung Lượng Artifact Đĩa (KB)",
        "Thời Gian Huấn Luyện (s)",
        "Đỉnh RAM Python Train (KB)",
        "Độ Trễ 1 Lần Dự Báo TB (ms)",
        "Độ Trễ 1 Lần Dự Báo P50 (ms)",
        "Độ Trễ 1 Lần Dự Báo P95 (ms)",
        "Thông Lượng (mẫu/giây)",
        "Đỉnh RAM Python Suy Luận (KB)",
        "Batch Test (ms)",
        "Ghi Chú Đường Suy Luận",
    ]
    df_out = df_out[cols_order]
    csv_path = ROOT_DIR / "outputs" / "published" / "model_benchmark_resources.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    proc_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    proc_info = {
        "logical_cores": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "ram_total_gb": round(vm.total / (1024.0**3), 2),
        "ram_available_gb": round(vm.available / (1024.0**3), 2),
        "process_rss_mb": round(proc_rss_mb, 2),
        "hardware": hw,
        "environment": env_full,
    }
    env_path = ROOT_DIR / "outputs" / "published" / "benchmark_environment.json"
    env_path.write_text(json.dumps(proc_info, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_path = ROOT_DIR / "outputs" / "published" / "plots" / "ctr_runtime_resource_benchmark.png"
    make_benchmark_chart(df_out, proc_info, plot_path)

    print("Saved CSV:", csv_path)
    print("Saved Env JSON:", env_path)
    print("Saved Chart:", plot_path)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
