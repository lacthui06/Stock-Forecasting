# Phân hệ Kiến trúc Mô hình (`src/models/`)

Phân hệ `src/models/` định nghĩa giao thức hợp đồng tensor và cài đặt **4 mô hình đối đầu** thực nghiệm trên cổ phiếu **`CTR.VN`** (cửa sổ cố định **`L = 5` phiên**, chân trời **`H ∈ {1, 5, 7}`**, đơn vị **VND**):
- **2 Statistical Baselines**: `LinearRegressionBaseline`, `ArimaBaseline` (`ARIMA(5,1,0)`)
- **2 Deep Learning Models**: `LSTMForecaster`, `CNN1DForecaster`

---

## 1. Danh mục các Module

| Module | Vai trò trong Pipeline `CTR.VN` (`L=5`) |
| :--- | :--- |
| [base.py](base.py) | Định nghĩa Protocol `ForecastModel` và hàm kiểm tra hợp đồng tensor `validate_input_tensor(x)` (`ndim=3`, `channels=1`, `min_lookback`). |
| [baselines.py](baselines.py) | `LinearRegressionBaseline` (OLS đa đầu ra trên 5 giá `Close` chuẩn hóa Z-score) và `ArimaBaseline(5,1,0)` (Statsmodels với `append(..., refit=False)` cho dự báo nhân quả). |
| [lstm.py](lstm.py) | `LSTMForecaster`: Mạng LSTM 2 tầng (`input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1`) đọc chuỗi 4 bước `log_return`. |
| [cnn.py](cnn.py) | `CNN1DForecaster`: Mạng tích chập 1D (`input_dim=1, channels=32, kernel_size=3, dropout=0.1`) gồm 2 khối `Conv1d → BatchNorm1d → ReLU` + `MaxPool1d` + `AdaptiveAvgPool1d`. |
| [factory.py](factory.py) | Hàm khởi tạo thống nhất `build_model(model_name, cfg, horizon)`. |

---

## 2. Sơ đồ Luồng Kiến trúc Tổng thể (4 Mô hình)

```mermaid
flowchart LR
    RAW["5 phiên Close (L = 5)"] -->|"Chuẩn hóa Z-score"| LR["Linear Regression<br/>(5 → H)"]
    RAW -->|"Sai phân d = 1"| AR["ARIMA(5,1,0)<br/>AR(5) + Kalman refit=False"]
    RAW -->|"4 bước Log-Return<br/>Shape: (B, 4, 1)"| DL_IN["Tensor (B, 4, 1)<br/>input_dim = 1"]
    DL_IN --> LSTM["LSTMForecaster<br/>2x LSTM(32) → Linear(32, H)"]
    DL_IN --> CNN["CNN1DForecaster<br/>Conv1d(1→32→16) → Linear(16, H)"]
    LSTM -->|"P_t · exp(r_hat)"| OUT["Dự báo H ∈ {1, 5, 7} VND"]
    CNN -->|"P_t · exp(r_hat)"| OUT
    LR --> OUT
    AR --> OUT
```

---

## 3. Chi tiết Kiến trúc & Luồng Tensor từng Mô hình

### 3.1. `LSTMForecaster` ([lstm.py](lstm.py))
- **Cấu hình thực tế (`CTR.VN`)**: `input_dim=1`, `hidden_dim=32`, `num_layers=2`, `dropout=0.1`, `horizon=H` (`H ∈ {1, 5, 7}`).
- **Luồng Tensor**:
```text
Input: (B, 4, 1)  [4 bước log_return tính từ 5 giá Close]
  │
  ▼  nn.LSTM(input_size=1, hidden_size=32, num_layers=2, dropout=0.1, batch_first=True)
Output sequence: (B, 4, 32)
  │
  ▼  Last Time-Step Readout: out[:, -1, :]
Hidden vector: (B, 32)
  │
  ▼  nn.Linear(32, H)
Log-Return Pred: (B, H)  ──►  Khôi phục giá VND: P_hat(t+h) = P_t * exp(r_hat)
```

### 3.2. `CNN1DForecaster` ([cnn.py](cnn.py))
- **Cấu hình thực tế (`CTR.VN`)**: `input_dim=1`, `channels=32` (`out_c1=32`, `out_c2=16`), `kernel_size=3`, `dropout=0.1`, `horizon=H`.
- **Luồng Tensor**:
```text
Input: (B, 4, 1)  ──►  Permute(0, 2, 1)  ──►  (B, 1, 4)
  │
  ▼  Block 1: Conv1d(1→32, k=3, pad=1) → BatchNorm1d(32) → ReLU → MaxPool1d(2)
Feature Map 1: (B, 32, 2)
  │
  ▼  Block 2: Conv1d(32→16, k=3, pad=1) → BatchNorm1d(16) → ReLU
Feature Map 2: (B, 16, 2)
  │
  ▼  AdaptiveAvgPool1d(1) → Flatten → Dropout(0.1) → Linear(16, H)
Log-Return Pred: (B, H)  ──►  Khôi phục giá VND: P_hat(t+h) = P_t * exp(r_hat)
```

### 3.3. Statistical Baselines ([baselines.py](baselines.py))
- **`LinearRegressionBaseline`**:
  ```text
  Input: (B, 5) [5 giá Close] ─► Z-score (Train mean/std) ─► Linear(5 → H) ─► Inverse Z-score ─► (B, H) VND
  ```
- **`ArimaBaseline(order=(5, 1, 0))`**:
  ```text
  Train Close (1D) ─► Sai phân d=1 ─► Fit AR(5) MLE ─► Val/Test: append(obs, refit=False) ─► forecast(H) VND
  ```

---

## 4. Quy mô Tham số & Hiệu năng Thực đo (`CTR.VN`, `L = 5`)

*(Số liệu đo thực tế trên CPU từ `outputs/published/model_benchmark_resources.csv`)*

| Mô hình | Tham số (`H=1`) | Tham số (`H=5`) | Tham số (`H=7`) | Kích thước đĩa (`H=1`) | Latency P50 (`H=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | `6` | `30` | `42` | `0.63 KB` | `0.055 ms` |
| **ARIMA(5,1,0)** | `6` | `6` | `6` | `5,644.77 KB` | `2.604 ms` |
| **1D-CNN (`C=32`)** | `1,793` | `1,861` | `1,895` | `13.62 KB` | `0.197 ms` |
| **LSTM (`32x2`)** | `12,961` | `13,093` | `13,159` | `55.15 KB` | `0.319 ms` |

---

## 5. Hợp đồng Tensor (Tensor Shapes Contract)

- **Deep Learning Input (`X`)**: `(Batch, 4, 1)` (`torch.float32`), trong đó `4 = L - 1` là 4 bước `log_return` liên tiếp từ `L = 5` phiên `Close` (`input_dim = 1`).
- **Deep Learning Output (`Y`)**: `(Batch, H)` (`H ∈ {1, 5, 7}`) trên không gian `log_return`, sau đó khôi phục về giá VND bằng `P_t * exp(r_hat)`.
- **Linear Regression Input/Output**: `(Batch, 5) → (Batch, H)` trên giá `Close` chuẩn hóa Z-score theo tập Train.
