# Module `predict` — Suy luận Đơn bước, Đa bước & Backtest (`CTR.VN`)

## 1. Thông Tin Mô-đun (Name & Metadata)

- **Tên mô-đun:** `src/predict` — StockVision (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND).
- **Nhánh áp dụng:** `main` (Expanding CV) & `rolling` (Fixed Rolling CV 600 phiên).
- **Tệp tài liệu chính thức:** `src/predict/README.md`

---

## 2. Mục Đích (Purpose)

Module điều phối suy luận trên các mô hình đã huấn luyện (`Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`), bảo đảm đồng bộ mốc xuất phát (`common_cohort`), thực hiện cả 2 chiến lược dự báo đa bước **Direct Multi-Output** và **Recursive Cuốn chiếu ("4 cũ + 1 mới")**, khôi phục giá VND nhân quả và phục vụ Backtest / Live Forecast cho `app.py`.

**Trách nhiệm và ranh giới:**
- `predict` chỉ gọi `models` để suy luận ở chế độ không cập nhật trọng số (`torch.no_grad()` / `refit=False`); không chạm vào trọng số huấn luyện hay đánh giá sai số thay `evaluation`.

---

## 3. Cơ Chế Suy Luận & Bản Đồ Source Files

### 3.1. Chiến lược Dự báo Đa bước (`H = 5` & `H = 7`, `L = 5`)

1. **Direct Multi-Output (`H = 5`, `H = 7`)**:
   - Dùng mô hình được huấn luyện trực tiếp đầu ra $H$ chiều.
   - 1 lần forward nhận `(B, 4, 1)` $\to$ xuất đồng thời vector `[r_hat_1, ..., r_hat_H]`, khôi phục giá VND: $\hat{P}_{t+h} = P_t \cdot \exp(\hat{r}_{t+h})$.
2. **Recursive Cuốn chiếu `"4 cũ + 1 mới"` (`H = 1` lặp `H` vòng)**:
   - Dùng checkpoint `H = 1` dự báo bước tiếp theo $\hat{P}_{t+1}$ (từ `rollout_torch_logreturn_recursive` / `rollout_linear_recursive`).
   - Trượt cửa sổ `L = 5`: loại giá cũ nhất, ghép 4 giá gần nhất + 1 giá vừa dự báo $\hat{P}_{t+1}$ để dự báo $\hat{P}_{t+2}$, lặp đủ $H$ vòng mà **tuyệt đối không đọc ground truth tương lai**.
3. **ARIMA(5,1,0) Causal Sequential (`predict_rolling`)**:
   - Khóa tham số `AR(5)` đã fit trên Train và cập nhật trạng thái tuần tự qua `append(refit=False)` khi tiến qua từng phiên.

### 3.2. Tệp Mã Nguồn (`src/predict/`)

| Tệp mã nguồn | Ký hiệu / Hàm chính | Việc đảm nhiệm |
| :--- | :--- | :--- |
| [alignment.py](alignment.py) | `build_prediction_table`, `assert_common_cohort`, `list_origins` | Đồng bộ mốc xuất phát `origin_date` và ngày đích `target_date` giữa 4 mô hình (VND). |
| [forecaster.py](forecaster.py) | `rollout_linear_recursive`, `rollout_torch_logreturn_recursive`, `forecast_direct`, `forecast_recursive`, `predict_window_set` | Thực thi suy luận hàng loạt Direct / Recursive và khôi phục giá VND nhân quả. |

---

## 4. Thảo Luận & Quyết Định Kỹ Thuật

- **Đánh đổi giữa `Direct` và `Recursive` trên `CTR.VN` (`L = 5`)** (`outputs/published/multistep_direct_vs_recursive.csv`):
  - Tại **`H = 5`**: `LSTM Recursive` đạt MAE (`1,527.14 VND`) và Directional Accuracy (`57.16%`) rất cao.
  - Tại **`H = 7`**: Do `L = 5` chỉ tạo `4` bước `log_return`, khi lặp 7 vòng trên dữ liệu tự đoán sẽ tích tụ sai số (khiến `1D-CNN Recursive` tụt `R²` xuống `0.408`). Ngược lại **`LSTM Direct`** tránh được lan truyền sai số, vươn lên dẫn đầu toàn bảng (`R² = 0.665`, `MAE = 1,707.14 VND`) và suy luận nhanh hơn `5–7x`.
