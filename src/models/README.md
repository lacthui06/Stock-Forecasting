# Phân hệ Kiến trúc Mô hình (Model Zoo)

Phân hệ `src/models/` định nghĩa giao thức hợp đồng tensor và cài đặt các kiến trúc mô hình học sâu (Deep Learning) cùng các mô hình đối chứng thống kê (Statistical Baselines).

---

## 1. Danh mục các Module

| Module | Mô tả vai trò |
| :--- | :--- |
| [base.py](base.py) | Định nghĩa Protocol `ForecastModel` và kiểm soát chặt chẽ hợp đồng kích thước đầu vào `validate_input_tensor(x)`. |
| [lstm.py](lstm.py) | `LSTMForecaster`: Mạng Vanilla LSTM hoặc Bidirectional LSTM (BiLSTM) 2 tầng (`hidden_dim=32..128`, Dropout=0.2). Khi `bidirectional=True`, ghép nối hidden state 2 chiều của tầng trên cùng `[h_forward; h_backward]`. |
| [cnn.py](cnn.py) | `CNN1DForecaster`: Mạng tích chập 1D gồm 2 khối Conv1D $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool $\to$ AdaptiveAvgPool1D $\to$ Dropout $\to$ Linear. |
| [baselines.py](baselines.py) | Các mô hình đối chứng: `LinearRegressionBaseline` (đa biến Scikit-Learn) và `ArimaBaseline(5,1,0)` (Statsmodels với cơ chế `apply(refit=False)` cho rolling-origin). |
| [factory.py](factory.py) | Hàm khởi tạo tự động `build_model(model_name, cfg, horizon)` hỗ trợ `'lstm'`, `'bilstm'`, `'cnn'`, `'lr'`, `'arima'`. |

---

## 2. Quy mô Tham số & So sánh Kiến trúc

| Kiến trúc | Tham số ($H=1$) | Tham số ($H=5$) | Đặc điểm nổi bật |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | 61 | 305 | Trọng số dồn vào $lag_1$ (~0.95), dự báo bám sát giá gần nhất. |
| **ARIMA(5,1,0)** | 5 | 5 | Ước lượng trên chuỗi sai phân bậc 1 ($d=1$), neo vào giá gốc $y_t$. |
| **1D-CNN** | 1,797 | 1,861 | Trích xuất đặc trưng không gian cục bộ siêu nhẹ, tốc độ inference cực nhanh. |
| **Vanilla LSTM** | 12,961 | 13,093 | Nắm bắt phụ thuộc tuần tự theo chiều xuôi thời gian. |
| **BiLSTM** | 34,113 | 34,373 | Quét ngữ cảnh 2 chiều (quá khứ $\leftrightarrow$ tương lai trong 60 ngày), đạt **Directional Accuracy 59.02%**! |

---

## 2. Hợp đồng Tensor (Tensor Shapes Contract)

- **Đầu vào Deep Learning ($X$)**: `(Batch_Size, Lookback=60, Channels=1)` với kiểu dữ liệu `torch.float32`.
- **Đầu ra Deep Learning ($Y$)**: `(Batch_Size, Horizon=5)` (hoặc `(Batch_Size, 1)` cho bài toán đơn bước).
- **CNN 1D**: Hoán vị nội bộ sang `(Batch_Size, 1, Lookback=60)` để phù hợp với chuẩn `torch.nn.Conv1d`.
