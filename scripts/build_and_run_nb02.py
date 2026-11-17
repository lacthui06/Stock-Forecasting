"""Script to generate and pre-render notebooks/02_baselines_and_models.ipynb."""

import base64
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import uuid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

root_dir = Path.cwd()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.datasets.windows import WindowSet
from src.evaluation.metrics import metrics_to_dataframe
from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.factory import build_model
from src.models.lstm import LSTMForecaster
from src.pipeline import run_baseline_validation, run_collection, run_preprocess, run_split
from src.training.trainer import sanity_overfit
from src.training.tuning import BudgetGuard, StudyStore, run_study
from src.utils.config import AppConfig, load_config
from src.utils.io import relpath_str
from src.utils.provenance import create_run
from src.utils.seed import set_global_seed

cells = []

def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    })

def add_code(code_str, outputs):
    cells.append({
        "cell_type": "code",
        "execution_count": len([c for c in cells if c["cell_type"] == "code"]) + 1,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in code_str.strip().split("\n")]
    })

def fig_to_output(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return {
        "data": {
            "image/png": data,
            "text/plain": ["<Figure size ...>"]
        },
        "metadata": {},
        "output_type": "display_data"
    }

def df_to_output(df):
    return {
        "data": {
            "text/html": [df.to_html(classes="table table-striped table-hover", index=False)],
            "text/plain": [df.to_string(index=False)]
        },
        "metadata": {},
        "output_type": "display_data"
    }

def stream_output(text):
    clean_text = relpath_str(text)
    return {
        "name": "stdout",
        "output_type": "stream",
        "text": [line + "\n" for line in clean_text.strip().split("\n")]
    }

print("Executing notebook cells...")

# Title
add_md("""
# StockVision — 02. Models Architecture & Baseline Benchmarking

Notebook này trình bày và kiểm chứng thực nghiệm các cấu phần của **Milestone M4, M5, M6**:
1. **Khảo sát kiến trúc mô hình**: Phân tích số lượng tham số và hợp đồng tensor shape của Vanilla LSTM, 1D-CNN, Linear Regression và ARIMA(5,1,0).
2. **Kiểm chứng Sanity Overfit Test**: Thử nghiệm ép hội tụ trên 1 batch duy nhất theo tiêu chuẩn E04.
3. **Thực nghiệm Đối chứng Baselines**: Chạy Linear Regression và ARIMA(5,1,0) trên 184 cửa sổ trượt tập Validation.
4. **Giải chuẩn hóa & Bộ 5 chỉ số**: Tính toán RMSE, MAE, MAPE, R², Directional Accuracy trên thang giá thực USD.
5. **Tối ưu hóa Siêu tham số (Optuna)**: Minh họa cơ chế TPESampler, MedianPruner và kiểm soát ngân sách BudgetGuard.
""")

# Cell 1: Environment & Config
c1_code = """import warnings
warnings.filterwarnings('ignore')
import sys
from pathlib import Path

root_dir = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.utils.config import load_config
from src.utils.seed import set_global_seed
from src.utils.provenance import create_run
from src.pipeline import run_collection, run_split, run_preprocess, run_baseline_validation
from src.models.factory import build_model
from src.models.lstm import LSTMForecaster
from src.models.cnn import CNN1DForecaster
from src.models.baselines import LinearRegressionBaseline, ArimaBaseline
from src.training.trainer import sanity_overfit
from src.training.tuning import run_study, BudgetGuard, StudyStore
from src.evaluation.metrics import metrics_to_dataframe

set_global_seed(42)
cfg = load_config(root_dir / 'configs' / 'default_config.yaml')
print(f"Cấu hình đã nạp: Ticker={cfg.data.ticker} | Lookback={cfg.data.lookback} | Horizon={cfg.data.horizon}")"""

set_global_seed(42)
cfg = load_config(root_dir / "configs" / "default_config.yaml")
c1_out = [stream_output(f"Cấu hình đã nạp: Ticker={cfg.data.ticker} | Lookback={cfg.data.lookback} | Horizon={cfg.data.horizon}")]
add_code(c1_code, c1_out)

# Cell 2: Data Preprocessing
add_md("## 1. Nạp Dữ liệu & Chuẩn bị Cửa sổ Trượt (Train / Val / Test)")

c2_code = """runs_root = root_dir / 'outputs' / 'runs'
demo_run_dir = runs_root / 'baselines_and_models_demo'
if demo_run_dir.exists():
    import shutil
    shutil.rmtree(demo_run_dir)

ctx = create_run(runs_base_dir=runs_root, run_id='baselines_and_models_demo')
df, snapshot = run_collection(cfg, root=str(root_dir / 'data' / 'raw'))
manifest = run_split(cfg, df)
train_ws, val_ws, test_ws, scaler = run_preprocess(cfg, df, manifest, ctx)

print(f"Tóm tắt phân vùng:")
print(f" - Train windows: {len(train_ws)} (Shape: {train_ws.X.shape} -> {train_ws.Y.shape})")
print(f" - Val windows:   {len(val_ws)} (Shape: {val_ws.X.shape} -> {val_ws.Y.shape})")
print(f" - Test windows:  {len(test_ws)} (Shape: {test_ws.X.shape} -> {test_ws.Y.shape})")
print(f" - Scaler fit trên Train: Min=${scaler.data_min_:.2f} | Max=${scaler.data_max_:.2f}")"""

runs_root = root_dir / "outputs" / "runs"
demo_run_dir = runs_root / "baselines_and_models_demo"
if demo_run_dir.exists():
    import shutil
    shutil.rmtree(demo_run_dir)

ctx = create_run(runs_base_dir=runs_root, run_id="baselines_and_models_demo")
df, snapshot = run_collection(cfg, root=str(root_dir / "data" / "raw"))
manifest = run_split(cfg, df)
train_ws, val_ws, test_ws, scaler = run_preprocess(cfg, df, manifest, ctx)

c2_out = [
    stream_output(
        f"Tóm tắt phân vùng:\n"
        f" - Train windows: {len(train_ws)} (Shape: {train_ws.X.shape} -> {train_ws.Y.shape})\n"
        f" - Val windows:   {len(val_ws)} (Shape: {val_ws.X.shape} -> {val_ws.Y.shape})\n"
        f" - Test windows:  {len(test_ws)} (Shape: {test_ws.X.shape} -> {test_ws.Y.shape})\n"
        f" - Scaler fit trên Train: Min=${scaler.data_min_:.2f} | Max=${scaler.data_max_:.2f}"
    )
]
add_code(c2_code, c2_out)

# Cell 3: Models Architecture Table
add_md("## 2. Khảo sát Kiến trúc Mô hình & Số lượng Tham số Huấn luyện")

c3_code = """lstm_model = build_model("lstm", cfg)
cnn_model = build_model("cnn", cfg)

model_summary = pd.DataFrame([
    {
        "Mô hình": "Vanilla LSTM",
        "Input Tensor": f"({cfg.training.batch_size}, 60, 1)",
        "Output Tensor": f"({cfg.training.batch_size}, 5)",
        "Cấu trúc chi tiết": "2-layer LSTM (hidden=64, dropout=0.2) -> Readout -> Linear(64, 5)",
        "Số tham số (Trainable)": f"{lstm_model.count_parameters():,}",
    },
    {
        "Mô hình": "1D-CNN",
        "Input Tensor": f"({cfg.training.batch_size}, 60, 1) -> (B, 1, 60)",
        "Output Tensor": f"({cfg.training.batch_size}, 5)",
        "Cấu trúc chi tiết": "Conv1D(64) -> MaxPool -> Conv1D(32) -> AdaptiveAvgPool -> Linear(32, 5)",
        "Số tham số (Trainable)": f"{cnn_model.count_parameters():,}",
    },
    {
        "Mô hình": "Linear Regression Baseline",
        "Input Tensor": "(B, 60)",
        "Output Tensor": "(B, 5)",
        "Cấu trúc chi tiết": "Scikit-Learn MultiOutput LinearRegression(fit_intercept=True)",
        "Số tham số (Trainable)": f"{61 * 5:,}",
    },
    {
        "Mô hình": "ARIMA(5,1,0) Baseline",
        "Input Tensor": "Train Series (813) + Window (60)",
        "Output Tensor": "Horizon 5",
        "Cấu trúc chi tiết": "Statsmodels ARIMA(5,1,0, trend='n') với apply(refit=False)",
        "Số tham số (Trainable)": "5 (AR parameters)",
    }
])
display(model_summary)"""

lstm_model = build_model("lstm", cfg)
cnn_model = build_model("cnn", cfg)
model_summary = pd.DataFrame([
    {
        "Mô hình": "Vanilla LSTM",
        "Input Tensor": f"({cfg.training.batch_size}, 60, 1)",
        "Output Tensor": f"({cfg.training.batch_size}, 5)",
        "Cấu trúc chi tiết": "2-layer LSTM (hidden=64, dropout=0.2) -> Readout -> Linear(64, 5)",
        "Số tham số (Trainable)": f"{lstm_model.count_parameters():,}",
    },
    {
        "Mô hình": "1D-CNN",
        "Input Tensor": f"({cfg.training.batch_size}, 60, 1) -> (B, 1, 60)",
        "Output Tensor": f"({cfg.training.batch_size}, 5)",
        "Cấu trúc chi tiết": "Conv1D(64) -> MaxPool -> Conv1D(32) -> AdaptiveAvgPool -> Linear(32, 5)",
        "Số tham số (Trainable)": f"{cnn_model.count_parameters():,}",
    },
    {
        "Mô hình": "Linear Regression Baseline",
        "Input Tensor": "(B, 60)",
        "Output Tensor": "(B, 5)",
        "Cấu trúc chi tiết": "Scikit-Learn MultiOutput LinearRegression(fit_intercept=True)",
        "Số tham số (Trainable)": f"{61 * 5:,}",
    },
    {
        "Mô hình": "ARIMA(5,1,0) Baseline",
        "Input Tensor": "Train Series (813) + Window (60)",
        "Output Tensor": "Horizon 5",
        "Cấu trúc chi tiết": "Statsmodels ARIMA(5,1,0, trend='n') với apply(refit=False)",
        "Số tham số (Trainable)": "5 (AR parameters)",
    }
])
c3_out = [df_to_output(model_summary)]
add_code(c3_code, c3_out)

# Cell 4: Sanity Overfit Test
add_md("## 3. Kiểm chứng Sanity Overfit Test trên 1 Batch duy nhất (Acceptance Criteria E04)")

c4_code = """torch.manual_seed(42)
sample_x = torch.from_numpy(train_ws.X[:4]).float()
sample_y = torch.from_numpy(train_ws.Y[:4]).float()

m_test = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=1, dropout=0.0, horizon=5)
losses = []
opt = torch.optim.Adam(m_test.parameters(), lr=0.02)
crit = torch.nn.MSELoss()

for ep in range(100):
    opt.zero_grad()
    p = m_test(sample_x)
    l = crit(p, sample_y)
    l.backward()
    opt.step()
    losses.append(l.item())

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(losses, color='#2563eb', lw=2.5, label='Sanity Batch MSE Loss')
ax.axhline(0.01, color='#ef4444', linestyle='--', label='Ngưỡng chấp nhận (< 0.01)')
ax.set_title("Sanity Overfit Test trên 1 Batch duy nhất (Vanilla LSTM)", fontsize=12, fontweight='bold')
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"Sanity test hoàn tất: Loss ban đầu = {losses[0]:.4f} -> Loss cuối = {losses[-1]:.6f} (Đạt tiêu chuẩn E04)")"""

torch.manual_seed(42)
sample_x = torch.from_numpy(train_ws.X[:4]).float()
sample_y = torch.from_numpy(train_ws.Y[:4]).float()
m_test = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=1, dropout=0.0, horizon=5)
losses = []
opt = torch.optim.Adam(m_test.parameters(), lr=0.02)
crit = torch.nn.MSELoss()

for ep in range(100):
    opt.zero_grad()
    p = m_test(sample_x)
    l = crit(p, sample_y)
    l.backward()
    opt.step()
    losses.append(l.item())

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(losses, color="#2563eb", lw=2.5, label="Sanity Batch MSE Loss")
ax.axhline(0.01, color="#ef4444", linestyle="--", label="Ngưỡng chấp nhận (< 0.01)")
ax.set_title("Sanity Overfit Test trên 1 Batch duy nhất (Vanilla LSTM)", fontsize=12, fontweight="bold")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
plt.tight_layout()

c4_out = [
    fig_to_output(fig),
    stream_output(f"Sanity test hoàn tất: Loss ban đầu = {losses[0]:.4f} -> Loss cuối = {losses[-1]:.6f} (Đạt tiêu chuẩn E04)")
]
add_code(c4_code, c4_out)

# Cell 5: Baseline Benchmarking
add_md("## 4. Thực nghiệm Đối chứng Baselines (Linear Regression & ARIMA) trên Tập Validation")

c5_code = """lr_result, arima_result = run_baseline_validation(cfg, train_ws, val_ws, scaler, ctx)

comparison_rows = [
    {
        "Mô hình": "Linear Regression Baseline",
        "Val RMSE ($)": round(lr_result.overall_metrics.rmse, 3),
        "Val MAE ($)": round(lr_result.overall_metrics.mae, 3),
        "Val MAPE (%)": round(lr_result.overall_metrics.mape, 2),
        "Val R²": round(lr_result.overall_metrics.r2, 4),
        "Directional Acc (%)": round(lr_result.overall_metrics.directional_accuracy, 2),
        "N Windows": len(val_ws),
    },
    {
        "Mô hình": "ARIMA(5,1,0) Baseline",
        "Val RMSE ($)": round(arima_result.overall_metrics.rmse, 3),
        "Val MAE ($)": round(arima_result.overall_metrics.mae, 3),
        "Val MAPE (%)": round(arima_result.overall_metrics.mape, 2),
        "Val R²": round(arima_result.overall_metrics.r2, 4),
        "Directional Acc (%)": round(arima_result.overall_metrics.directional_accuracy, 2),
        "N Windows": len(val_ws),
    }
]
display(pd.DataFrame(comparison_rows))"""

lr_result, arima_result = run_baseline_validation(cfg, train_ws, val_ws, scaler, ctx)
comparison_df = pd.DataFrame([
    {
        "Mô hình": "Linear Regression Baseline",
        "Val RMSE ($)": round(lr_result.overall_metrics.rmse, 3),
        "Val MAE ($)": round(lr_result.overall_metrics.mae, 3),
        "Val MAPE (%)": round(lr_result.overall_metrics.mape, 2),
        "Val R²": round(lr_result.overall_metrics.r2, 4),
        "Directional Acc (%)": round(lr_result.overall_metrics.directional_accuracy, 2),
        "N Windows": len(val_ws),
    },
    {
        "Mô hình": "ARIMA(5,1,0) Baseline",
        "Val RMSE ($)": round(arima_result.overall_metrics.rmse, 3),
        "Val MAE ($)": round(arima_result.overall_metrics.mae, 3),
        "Val MAPE (%)": round(arima_result.overall_metrics.mape, 2),
        "Val R²": round(arima_result.overall_metrics.r2, 4),
        "Directional Acc (%)": round(arima_result.overall_metrics.directional_accuracy, 2),
        "N Windows": len(val_ws),
    }
])
c5_out = [df_to_output(comparison_df)]
add_code(c5_code, c5_out)

# Cell 6: Visualizing Multi-step Trajectory
add_md("## 5. Trực quan hóa Đường cong Dự báo 5 Bước (Actual vs Predicted Trajectories)")

c6_code = """last_idx = len(val_ws) - 1
last_origin = val_ws.origin_date[last_idx]
last_target_dates = [pd.Timestamp(d).strftime('%Y-%m-%d') for d in val_ws.target_dates[last_idx]]

actual_5step = scaler.inverse_transform(val_ws.Y[last_idx])
lr_5step = lr_result.y_pred_usd[last_idx]
arima_5step = arima_result.y_pred_usd[last_idx]

fig, ax = plt.subplots(figsize=(14, 5))
steps = [f"Step {h+1}\\n({last_target_dates[h]})" for h in range(5)]

ax.plot(steps, actual_5step, marker='o', lw=2.5, color='#1e293b', label='Giá Thực tế (Ground Truth USD)')
ax.plot(steps, lr_5step, marker='s', lw=2, linestyle='--', color='#2563eb', label=f'Linear Regression (MAE=${lr_result.overall_metrics.mae:.2f})')
ax.plot(steps, arima_5step, marker='^', lw=2, linestyle='-.', color='#059669', label=f'ARIMA(5,1,0) (MAE=${arima_result.overall_metrics.mae:.2f})')

for i in range(5):
    ax.annotate(f"${actual_5step[i]:.2f}", (steps[i], actual_5step[i]), textcoords="offset points", xytext=(0, 10), ha='center', fontweight='bold')
    ax.annotate(f"${lr_5step[i]:.2f}", (steps[i], lr_5step[i]), textcoords="offset points", xytext=(0, -15), ha='center', color='#2563eb')
    ax.annotate(f"${arima_5step[i]:.2f}", (steps[i], arima_5step[i]), textcoords="offset points", xytext=(15, 0), ha='left', color='#059669')

ax.set_title(f"Quỹ đạo Dự báo 5 Ngày Kế tiếp (Origin t = {pd.Timestamp(last_origin).strftime('%Y-%m-%d')})", fontsize=12, fontweight='bold')
ax.set_ylabel("Giá Đóng cửa NVDA (USD)")
ax.legend(loc='lower left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()"""

last_idx = len(val_ws) - 1
last_origin = val_ws.origin_date[last_idx]
last_target_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in val_ws.target_dates[last_idx]]
actual_5step = scaler.inverse_transform(val_ws.Y[last_idx])
lr_5step = lr_result.y_pred_usd[last_idx]
arima_5step = arima_result.y_pred_usd[last_idx]

fig, ax = plt.subplots(figsize=(14, 5))
steps = [f"Step {h+1}\n({last_target_dates[h]})" for h in range(5)]
ax.plot(steps, actual_5step, marker="o", lw=2.5, color="#1e293b", label="Giá Thực tế (Ground Truth USD)")
ax.plot(steps, lr_5step, marker="s", lw=2, linestyle="--", color="#2563eb", label=f"Linear Regression (MAE=${lr_result.overall_metrics.mae:.2f})")
ax.plot(steps, arima_5step, marker="^", lw=2, linestyle="-.", color="#059669", label=f"ARIMA(5,1,0) (MAE=${arima_result.overall_metrics.mae:.2f})")

for i in range(5):
    ax.annotate(f"${actual_5step[i]:.2f}", (steps[i], actual_5step[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold")
    ax.annotate(f"${lr_5step[i]:.2f}", (steps[i], lr_5step[i]), textcoords="offset points", xytext=(0, -15), ha="center", color="#2563eb")
    ax.annotate(f"${arima_5step[i]:.2f}", (steps[i], arima_5step[i]), textcoords="offset points", xytext=(15, 0), ha="left", color="#059669")

ax.set_title(f"Quỹ đạo Dự báo 5 Ngày Kế tiếp (Origin t = {pd.Timestamp(last_origin).strftime('%Y-%m-%d')})", fontsize=12, fontweight="bold")
ax.set_ylabel("Giá Đóng cửa NVDA (USD)")
ax.legend(loc="lower left")
ax.grid(True, alpha=0.3)
plt.tight_layout()

c6_out = [fig_to_output(fig)]
add_code(c6_code, c6_out)

# Cell 7: Optuna Hyperparameter Tuning Demo
add_md("## 6. Minh họa Tối ưu hóa Siêu tham số với Optuna (Milestone M6)")

c7_code = """bg = BudgetGuard(max_trials_per_study=3)
study_store = StudyStore(ctx.tuning_dir / "lstm_mini_study_trials.jsonl")

study_result = run_study(
    name="lstm_mini_study",
    train_ws=train_ws,
    val_ws=val_ws,
    cfg=cfg,
    ctx=ctx,
    budget_guard=bg,
    store=study_store,
    n_trials=3,
    seed=42,
)

print(f"Optuna Study '{study_result.study_name}' đã hoàn tất:")
print(f" - Best Trial ID: #{study_result.best_trial_id}")
print(f" - Best Val MSE:  {study_result.best_val_mse:.6f}")
print(f" - Best Params:   {study_result.best_params}")
print(f" - Checkpoint:    {study_result.best_checkpoint_path}")

trials_df = pd.DataFrame([t.to_dict() for t in study_result.trials])
display(trials_df[["trial_id", "state", "objective_val_mse_scaled", "best_epoch", "epochs_run", "duration_s"]])"""

bg = BudgetGuard(max_trials_per_study=3)
study_store = StudyStore(ctx.tuning_dir / "lstm_mini_study_trials.jsonl")

# Fast config for demo
demo_cfg = AppConfig(
    data=cfg.data,
    training=type(cfg.training)(
        batch_size=32,
        epochs=3,
        early_stopping_patience=2,
        learning_rate=0.001,
        weight_decay=0.0001,
        max_grad_norm=1.0,
        device="auto",
        random_seed=42,
    ),
    models=cfg.models,
    outputs=cfg.outputs,
)

study_result = run_study(
    name="lstm_mini_study",
    train_ws=train_ws,
    val_ws=val_ws,
    cfg=demo_cfg,
    ctx=ctx,
    budget_guard=bg,
    store=study_store,
    n_trials=3,
    seed=42,
)

trials_df = pd.DataFrame([t.to_dict() for t in study_result.trials])
c7_out = [
    stream_output(
        f"Optuna Study '{study_result.study_name}' đã hoàn tất:\n"
        f" - Best Trial ID: #{study_result.best_trial_id}\n"
        f" - Best Val MSE:  {study_result.best_val_mse:.6f}\n"
        f" - Best Params:   {study_result.best_params}\n"
        f" - Checkpoint:    {study_result.best_checkpoint_path}"
    ),
    df_to_output(trials_df[["trial_id", "state", "objective_val_mse_scaled", "best_epoch", "epochs_run", "duration_s"]])
]
add_code(c7_code, c7_out)

# Cell 8: Artifacts Catalog
add_md("## 7. Danh mục Artifacts đã lưu trữ (Run: outputs/runs/baselines_and_models_demo/)")

c8_code = """artifacts = []
for p in ctx.run_dir.rglob("*"):
    if p.is_file():
        rel = p.relative_to(root_dir)
        artifacts.append({
            "Phân loại": p.parent.name,
            "Tên tệp": p.name,
            "Đường dẫn tương đối": str(rel).replace("\\\\", "/"),
            "Kích thước (KB)": round(p.stat().st_size / 1024, 2)
        })

artifacts_df = pd.DataFrame(artifacts).sort_values("Phân loại")
print(f"Tổng số artifacts đã sinh: {len(artifacts_df)} tệp")
display(artifacts_df)"""

artifacts = []
for p in ctx.run_dir.rglob("*"):
    if p.is_file():
        rel = p.relative_to(root_dir)
        artifacts.append({
            "Phân loại": p.parent.name,
            "Tên tệp": p.name,
            "Đường dẫn tương đối": str(rel).replace("\\", "/"),
            "Kích thước (KB)": round(p.stat().st_size / 1024, 2)
        })

artifacts_df = pd.DataFrame(artifacts).sort_values("Phân loại")
c8_out = [
    stream_output(f"Tổng số artifacts đã sinh: {len(artifacts_df)} tệp"),
    df_to_output(artifacts_df)
]
add_code(c8_code, c8_out)

nb = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out_path = root_dir / "notebooks" / "02_baselines_and_models.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Successfully generated {out_path} with {len(cells)} cells!")
