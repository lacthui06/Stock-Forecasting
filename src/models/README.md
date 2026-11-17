# Phân hệ Kiến trúc Mô hình (Model Zoo)

Phân hệ `src/models/` định nghĩa giao thức hợp đồng tensor và cài đặt các kiến trúc mô hình học sâu (Deep Learning) cùng các mô hình đối chứng thống kê (Statistical Baselines).

---

## 1. Danh mục các Module

| Module | Mô tả vai trò |
| :--- | :--- |
| [base.py](base.py) | Định nghĩa Protocol `ForecastModel` và kiểm soát chặt chẽ hợp đồng kích thước đầu vào `validate_input_tensor(x)`. |
| [lstm.py](lstm.py) | `LSTMForecaster`: Mạng Vanilla LSTM 2 tầng (`hidden_dim=64`, Dropout=0.2), trích xuất vector ẩn ở bước cuối chiếu sang $H$ bước tương lai. |
| [cnn.py](cnn.py) | `CNN1DForecaster`: Mạng tích chập 1D gồm 2 khối Conv1D $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool $\to$ AdaptiveAvgPool1D $\to$ Dropout $\to$ Linear. |
| [baselines.py](baselines.py) | Các mô hình đối chứng: `LinearRegressionBaseline` (đa biến Scikit-Learn) và `ArimaBaseline(5,1,0)` (Statsmodels với cơ chế `apply(refit=False)` cho rolling-origin). |
| [factory.py](factory.py) | Hàm khởi tạo tự động `build_model(model_name, cfg, horizon)` đồng bộ với cấu hình tập trung `AppConfig`. |

---

## 2. Hợp đồng Tensor (Tensor Shapes Contract)

- **Đầu vào Deep Learning ($X$)**: `(Batch_Size, Lookback=60, Channels=1)` với kiểu dữ liệu `torch.float32`.
- **Đầu ra Deep Learning ($Y$)**: `(Batch_Size, Horizon=5)` (hoặc `(Batch_Size, 1)` cho bài toán đơn bước).
- **CNN 1D**: Hoán vị nội bộ sang `(Batch_Size, 1, Lookback=60)` để phù hợp với chuẩn `torch.nn.Conv1d`.
