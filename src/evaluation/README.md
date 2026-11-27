# Module `evaluation` — Chỉ số Đo lường (VND) & Trực quan hóa (`CTR.VN`)

## 1. Thông Tin Mô-đun (Name & Metadata)

- **Tên mô-đun:** `src/evaluation` — StockVision (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND).
- **Nhánh áp dụng:** `main` (Expanding CV) & `rolling` (Fixed Rolling CV 600 phiên).
- **Tệp tài liệu chính thức:** `src/evaluation/README.md`

---

## 2. Mục Đích (Purpose)

Module phụ trách tính toán bộ 5 thước đo định lượng chuẩn cho bài toán Hồi quy chuỗi thời gian tài chính theo đơn vị **VND** và sinh các biểu đồ khoa học 200–300 DPI phục vụ `notebooks/`, `walkthrough.md` và `report/index.html`.

**Trách nhiệm và ranh giới:**
- **Độc lập một chiều**: `evaluation` chỉ đọc mảng giá thực tế (`y_true`), giá dự báo (`y_pred`), giá gốc (`y_origin`) và các file CSV trong `outputs/published/`; **tuyệt đối không import ngược `src/models` hay `src/training`**.

---

## 3. Thước Đo Chuẩn & Bản Đồ Source Files

### 3.1. Công thức 5 Chỉ số Đo lường (`VND`)

1. **RMSE (Root Mean Squared Error, VND)**: $\sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}$ — phạt nặng các sai số lớn tại các phiên giật trần/sàn $\pm 7\%$ HOSE.
2. **MAE (Mean Absolute Error, VND)**: $\frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|$ — độ lệch tuyệt đối trung bình tính trực tiếp bằng VND.
3. **MAPE (%)**: $\frac{100\%}{N} \sum_{i=1}^N \left| \frac{y_i - \hat{y}_i}{y_i + \epsilon} \right|$ ($\epsilon = 10^{-8}$ chống chia cho `0`).
4. **$R^2$ Score**: $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ — mức độ khớp phương sai giá thực tế.
5. **Directional Accuracy — DA (%)**: $\frac{100\%}{N} \sum_{i=1}^N \mathbb{I}\left(\text{sign}(y_i - y_{\text{orig}, i}) == \text{sign}(\hat{y}_i - y_{\text{orig}, i})\right)$ — tỷ lệ đoán đúng chiều tăng/giảm so với phiên xuất phát $P_t$.

### 3.2. Tệp Mã Nguồn (`src/evaluation/`)

| Tệp mã nguồn | Ký hiệu / Hàm chính | Việc đảm nhiệm |
| :--- | :--- | :--- |
| [metrics.py](metrics.py) | `calculate_metrics`, `calculate_multistep_metrics`, `metrics_to_dataframe`, `EvaluationMetrics` | Tính toán 5 metrics chuẩn VND, kiểm tra đồng khớp độ dài (`ShapeError`). |
| [plots.py](plots.py) | `plot_loss_curves`, `plot_multistep_trajectories`, `plot_error_by_step`, `plot_model_comparison_bar`, `plot_residual_distribution` | Engine vẽ biểu đồ toàn khổ ngang không chồng chữ phục vụ phân tích & báo cáo. |

---

## 4. Thảo Luận & Quyết Định Kỹ Thuật

- **Nguyên tắc liêm chính số liệu (Numerical Honesty)**: Mọi biểu đồ trong `outputs/published/plots/` (Heatmaps `H=1/5/7`, `Learning Curves`, `Direct vs Recursive`, `3-Case Input Ablation`, `Validation Audit`, `CPU Benchmark`) đều đọc trực tiếp từ kết quả chạy thật trên `CTR.VN`, không chỉnh sửa ngưỡng hay che giấu trường hợp thua baseline.
- **Khắc phục sai lầm khi tính `DA`**: Với đa bước `h = 1..H`, chiều tăng/giảm tại mỗi bước $t+h$ phải so sánh so với **giá gốc tại phiên xuất phát $P_t$** (`y_orig = np.repeat(X[:, -1], H)`), bảo đảm nhất quán giữa `Single-Split`, `Expanding CV` và `Rolling CV`.
