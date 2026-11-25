# Trained Model Checkpoints & Architecture Contracts (`CTR.VN`, `L = 5`)

Thư mục lưu trữ trọng số PyTorch đại diện cho cổ phiếu Viettel Construction (`CTR.VN`, `L = 5`, `H = 1`) và trọn bộ model artifacts (Single-Split, Expanding CV, Rolling CV, `H = 1, 5, 7`) được xuất bản đồng thời tại `outputs/published/models/registry.json` phục vụ trực tiếp cho ứng dụng web Streamlit (`app.py`).

---

## 1. Danh mục Mô hình Đã Xuất bản (`models/` & `outputs/published/models/`)

| File Checkpoint | Mô hình & Cấu hình | Mã CP & Cửa sổ | Test RMSE (VND) | Test MAE (VND) | Mã băm SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| [`lstm_single_best.pt`](lstm_single_best.pt) | **LSTM** (`hidden_dim=32`, `num_layers=2`, `dropout=0.1`) | `CTR.VN`, `L=5`, `H=1` | 1,220.118 | 880.146 | `e54ff8f4f3395a056a856b0c41a6422f97749539b8fb02e6d66093aee7a5172f` |
| [`cnn_single_best.pt`](cnn_single_best.pt) | **1D-CNN** (`channels=32`, `kernel_size=3`, `dropout=0.1`) | `CTR.VN`, `L=5`, `H=1` | 1,270.220 | 945.422 | `118b0d4cbd0fc3daea75acc5a726379b3d26636768dd5121d1b43334b9aa79b1` |
| [`outputs/published/models/`](../outputs/published/models/registry.json) | Đầy đủ 4 lớp mô hình (`Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`) | `CTR.VN`, `L=5`, `H in {1,5,7}` | Theo từng strategy | Theo từng strategy | Xem `registry.json` |

---

## 2. Hợp đồng Tensor (`L = 5`)

* **Không gian đầu vào Deep Learning**: Từ $L = 5$ giá đóng cửa gần nhất $[P_{t-4}, \dots, P_t]$, trích xuất chuỗi $L - 1 = 4$ bước Log-Return dừng $I(0)$:
  $$\mathbf{X} \in \mathbb{R}^{B \times 4 \times 1}, \quad \text{dtype} = \text{float32}$$
* **Đầu ra mô hình**: Dự báo Log-Return tương lai $\mathbf{Y} \in \mathbb{R}^{B \times H}$ ($H \in \{1, 5, 7\}$) rồi khôi phục về giá VND: $\hat{P}_{t+h} = P_t \exp(\hat{r}_{t+h})$.

---

## 3. Hướng dẫn Nạp Checkpoint Trong PyTorch

```python
import torch
from src.models.lstm import LSTMForecaster

ckpt = torch.load("models/lstm_single_best.pt", map_location="cpu", weights_only=False)
model = LSTMForecaster(**{k: v for k, v in ckpt["arch"].items() if k != "lookback"})
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Đầu vào: 4 bước Log Return từ L=5 phiên gần nhất
sample_ret = torch.randn(1, 4, 1, dtype=torch.float32)
with torch.no_grad():
    pred_log_ret = model(sample_ret)
print("Output shape:", pred_log_ret.shape)  # torch.Size([1, 1])
```
