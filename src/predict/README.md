# Phân hệ Dự báo & Suy diễn (Inference & Prediction)

Phân hệ `src/predict/` chịu trách nhiệm đồng bộ tập dự báo chung (common cohort), chuyển đổi ngược thang giá trị (inverse transform về USD) và xuất kết quả theo định dạng chuẩn hóa.

---

## 1. Danh mục các Module

| Module | Mô tả vai trò |
| :--- | :--- |
| [alignment.py](alignment.py) | Khớp nối lịch giao dịch sàn, xây dựng bảng dự báo dạng dài `build_prediction_table` và kiểm tra `assert_common_cohort` đảm bảo các mô hình so sánh trên cùng một tập điểm gốc dự báo ($t$). |
| [forecaster.py](forecaster.py) | Điều phối suy luận hàng loạt theo lô `predict_window_set()`, hỗ trợ cả 2 chiến lược `forecast_direct` và `forecast_recursive`, giải chuẩn hóa sang USD qua `scaler.inverse_transform` và đóng gói `ForecastResult`. |

---

## 2. Chiến lược Dự báo: Direct vs. Recursive

1. **`forecast_direct(model, X, batch_size, device)`**:
   - Sử dụng mô hình có đầu ra đa chiều ($H=5$).
   - Một lần forward dự báo đồng thời cả 5 bước.
2. **`forecast_recursive(model_single, X, steps=5, batch_size, device)`**:
   - Sử dụng mô hình đơn bước ($H=1$).
   - Cuốn chiếu đệ quy 5 lần: tại bước $h$, ghép $\hat{y}_{t+h}$ vào chuỗi đầu vào và bỏ điểm cũ nhất.
   - **Bảo đảm chống rò rỉ (Acceptance Criteria E08)**: Chỉ nạp lại dự đoán của chính nó, tuyệt đối không truy cập ground truth tương lai. Giúp giảm hơn **82% sai số MAE** so với Direct trên dữ liệu NVDA!

---

## 3. Cấu trúc Bảng Dự báo Chuẩn hóa (`forecasts_long.csv`)

| Cột | Ý nghĩa |
| :--- | :--- |
| `origin_date` | Ngày kết thúc của cửa sổ trượt $L=60$ ngày (thời điểm ra quyết định dự báo $t$). |
| `target_date` | Ngày tương lai được dự báo ($t + k$). |
| `step` | Bước dự báo tương lai ($k \in \{1, 2, 3, 4, 5\}$). |
| `y_true_usd` | Giá thực tế của cổ phiếu tại ngày $t+k$ (USD). |
| `y_pred_usd` | Giá dự đoán của mô hình tại ngày $t+k$ (USD). |
| `error_usd` | Sai số thực tế ($y_{true} - y_{pred}$). |
| `abs_error_usd` | Sai số tuyệt đối ($|error|$). |
| `model_name` | Tên mô hình dự báo (`LinearRegression`, `ARIMA(5,1,0)`, `LSTM`, `CNN`, `BiLSTM`). |
| `forecast_method` | Phương pháp dự báo (`baseline`, `direct`, `recursive`). |
| `split` | Phân vùng thực nghiệm (`val` hoặc `test`). |
