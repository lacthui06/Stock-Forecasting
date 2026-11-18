# Trained Model Checkpoints & Architecture Contracts

Thư mục chứa các trọng số mô hình tốt nhất (best checkpoints) đã được tuyển chọn và khóa thông qua tối ưu hóa siêu tham số Optuna dưới sự giám sát của `BudgetGuard` trên tập Validation, và đánh giá độc lập trên tập Test (Milestone M8 - M10).

---

## 1. Danh mục Mô hình Đã Xuất bản (Published Checkpoints)

| File Checkpoint | Mô hình & Cấu hình | Mục tiêu | Số tham số | Val Scaled MSE | Test MAE (USD) | Mã băm SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`bilstm_single_best.pt`](bilstm_single_best.pt) | **BiLSTM Single-Step** (`hidden_dim=32`, `num_layers=2`, `dropout=0.0`) | $H=1$ (Phiên $t+1$) & Recursive Rollout | 34,113 | **0.000743** (Trial #3) | **$4.718** (H=1) / **$8.721** (H=5) | `4e319b5164edde2caa86df8feca578a9a0900820a8f339fcc06eed0abc9c3f87` |
| [`bilstm_direct5_best.pt`](bilstm_direct5_best.pt) | **BiLSTM Direct-5** (`hidden_dim=128`, `num_layers=1`, `dropout=0.1`) | $H=5$ Direct Multi-Output | 135,429 | **0.002052** (Trial #5) | $10.273 | `7379a0bf73beb47465b18adf1a346cfac4762b5e46394b8a893c2474d5026f5f` |
| [`lstm_single_best.pt`](lstm_single_best.pt) | **Vanilla LSTM Single** (`hidden_dim=32`, `num_layers=2`, `dropout=0.2`) | $H=1$ & Recursive Rollout | 12,961 | 0.003333 (Trial #0) | $19.444 (H=1) / $20.540 (H=5) | `5d753953df519848974ed3e09474bdf343827ae15a7381181d897478014fcc16` |
| [`cnn_single_best.pt`](cnn_single_best.pt) | **1D-CNN Single** (`channels=32`, `kernel_size=3`, `dropout=0.2`) | $H=1$ & Recursive Rollout | 1,793 | 0.008623 (Trial #1) | $14.361 (H=1) / $16.890 (H=5) | `fca237d4ed83e6c67817e8d691f911060a93088c6fd8f942da41ebae5ae3b3ce` |

---

## 2. Hợp đồng Tensor (Tensor Contracts)

* **Input Tensor Shape ($X$)**:
  $$\mathbf{X} \in \mathbb{R}^{B \times 60 \times 1}$$
  Trong đó $B$ là batch size, $L = 60$ là số phiên lịch sử quan sát (lookback window), $C = 1$ là đặc trưng giá đóng cửa đã qua chuẩn hóa (`MinMaxScaler`).
* **Output Tensor Shape ($Y$)**:
  * Mô hình Single-Step ($H = 1$): $\mathbf{Y} \in \mathbb{R}^{B \times 1}$
  * Mô hình Direct ($H = 5$): $\mathbf{Y} \in \mathbb{R}^{B \times 5}$
* **Kiểu dữ liệu**: `torch.float32`.

---

## 3. Hướng dẫn Nạp Mô hình trong PyTorch (Load Checkpoint Example)

```python
import torch
from src.models.lstm import LSTMForecaster
from src.training.checkpoint import load_checkpoint

# 1. Khởi tạo kiến trúc BiLSTM Single-Step
model = LSTMForecaster(
    input_dim=1,
    hidden_dim=32,
    num_layers=2,
    dropout=0.0,
    horizon=1,
    bidirectional=True
)

# 2. Nạp trọng số đã lưu và kiểm định tính toàn vẹn
load_checkpoint("models/bilstm_single_best.pt", model)
model.eval()

# 3. Suy luận trên batch mẫu (B=1, L=60, C=1)
sample_x = torch.randn(1, 60, 1, dtype=torch.float32)
with torch.no_grad():
    pred_step1 = model(sample_x)
print("Output shape:", pred_step1.shape)  # torch.Size([1, 1])
```

---

## 4. Kiểm định Toàn vẹn Checkpoint (Integrity Check)

Tất cả các file checkpoint đều lưu kèm metadata nguyên tử gồm:
* `epoch`: Vòng lặp đạt validation loss thấp nhất.
* `val_loss`: Validation MSE scaled tương ứng.
* `model_state_dict`: Trọng số của các layers.
* `optimizer_state_dict`: Trạng thái optimizer AdamW tại thời điểm lưu.
* `checkpoint_sha256`: Chữ ký bảo đảm file không bị can thiệp hay sửa đổi ngoài luồng.
