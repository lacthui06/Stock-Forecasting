# Module `models` — Kiến trúc 4 Mô hình Đối đầu (`CTR.VN`)

## 1. Thông Tin Mô-đun (Name & Metadata)

- **Tên mô-đun:** `src/models` — StockVision (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND).
- **Nhánh áp dụng:** `main` (Expanding CV) & `rolling` (Fixed Rolling CV 600 phiên).
- **Tệp tài liệu chính thức:** `src/models/README.md`

---

## 2. Mục Đích (Purpose)

Module định nghĩa hợp đồng tensor đầu vào/ra và cài đặt đúng **4 mô hình đối đầu** thực nghiệm trên `CTR.VN` (`L = 5`, `H ∈ {1, 5, 7}`, VND): `LinearRegressionBaseline`, `ArimaBaseline` (`ARIMA(5,1,0)`), `LSTMForecaster` và `CNN1DForecaster`.

**Trách nhiệm và ranh giới:**
- `models` chỉ định nghĩa kiến trúc mạng / ước lượng thống kê và kiểm tra shape (`validate_input_tensor`); quá trình huấn luyện (`Adam`, `HuberLoss`, `20 epochs`) do `training`/scripts điều phối, còn suy luận đa bước do `predict` thực hiện.

---

## 3. Kiến Trúc Mô Hình, Luồng Tensor & Bản Đồ File

### 3.1. Sơ đồ Kiến trúc Tổng thể (4 Mô hình)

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

### 3.2. Chi tiết Kiến trúc & Luồng Tensor từng Mô hình

- **`LSTMForecaster` (`lstm.py`)** — `input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H`:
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

- **`CNN1DForecaster` (`cnn.py`)** — `input_dim=1, channels=32 (32→16), kernel_size=3, dropout=0.1, horizon=H`:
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

- **`LinearRegressionBaseline` & `ArimaBaseline` (`baselines.py`)**:
  - `LinearRegressionBaseline`: `(B, 5)` `Close` $\to$ `Z-score (Train)` $\to$ `Linear(5 → H)` $\to$ `Inverse Z-score` $\to$ `(B, H) VND`.
  - `ArimaBaseline(5,1,0)`: `Train Close (1D)` $\to$ Sai phân `d=1` $\to$ `AR(5)` MLE $\to$ `append(obs, refit=False)` $\to$ `forecast(H) VND`.

### 3.3. Quy mô Tham số & Hiệu năng Thực đo (`model_benchmark_resources.csv`)

| Mô hình | Tham số (`H=1`) | Tham số (`H=5`) | Tham số (`H=7`) | Kích thước đĩa (`H=1`) | Latency P50 (`H=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | `6` | `30` | `42` | `0.63 KB` | `0.055 ms` |
| **ARIMA(5,1,0)** | `6` | `6` | `6` | `5,644.77 KB` | `2.604 ms` |
| **1D-CNN (`C=32`)** | `1,793` | `1,861` | `1,895` | `13.62 KB` | `0.197 ms` |
| **LSTM (`32×2`)** | `12,961` | `13,093` | `13,159` | `55.15 KB` | `0.319 ms` |

### 3.4. Bản Đồ File Mã Nguồn (`src/models/`)

| Tệp mã nguồn | Ký hiệu / Hàm chính | Việc đảm nhiệm |
| :--- | :--- | :--- |
| [base.py](base.py) | `ForecastModel`, `validate_input_tensor` | Giao thức chung và kiểm tra `ndim=3`, `channels`, `min_lookback`. |
| [baselines.py](baselines.py) | `LinearRegressionBaseline`, `ArimaBaseline`, `predict_rolling` | Cài đặt 2 baseline OLS & ARIMA(5,1,0) nhân quả. |
| [lstm.py](lstm.py) | `LSTMForecaster` | Mạng LSTM 2 tầng đọc chuỗi tuần tự. |
| [cnn.py](cnn.py) | `CNN1DForecaster` | Mạng tích chập 1D 2 block + pooling nhẹ gọn (~7× nhẹ hơn LSTM). |
| [factory.py](factory.py) | `build_model` | Hàm khởi tạo thống nhất theo cấu hình. |

---

## 4. Thảo Luận & Quyết Định Kỹ Thuật

- **Hợp đồng Tensor linh hoạt `input_dim`**: Kiến trúc `LSTMForecaster` & `CNN1DForecaster` hỗ trợ `input_dim=1` (chính thức: `4` bước `log_return` shape `(B, 4, 1)`) lẫn `input_dim=4` (nhánh đối chứng `4F`: `(B, 5, 4)`). Qua kiểm nghiệm thực tế (`input_ablation_results.csv`), `input_dim=1` đạt độ ổn định tốt nhất trên tập dữ liệu ngắn `CTR.VN`.
- **Chi phí mô hình**: `1D-CNN` chỉ có `1,793` tham số (`13.62 KB` đĩa, nhanh nhất trong hai mạng DL), trong khi `LSTM` (`12,961` tham số, `55.15 KB`) giữ lợi thế vượt trội ở chân trời dài `H = 7` (`R² = 0.665`).
