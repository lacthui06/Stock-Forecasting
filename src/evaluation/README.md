# Phân hệ Đo lường & Đánh giá (Evaluation Metrics)

Phân hệ `src/evaluation/` tính toán các thước đo định lượng chuẩn xác cho bài toán Hồi quy chuỗi thời gian, bảo vệ chống lỗi số học và định dạng bảng báo cáo so sánh.

---

## 1. Danh mục các Module

| Module | Mô tả vai trò |
| :--- | :--- |
| [metrics.py](metrics.py) | Cài đặt các hàm tính toán `calculate_metrics()`, phân rã đa bước `calculate_multistep_metrics()`, và hàm chuyển đổi sang bảng `metrics_to_dataframe()`. |

---

## 2. Công thức và Định nghĩa 5 Chỉ số Đo lường

1. **RMSE (Root Mean Squared Error)**:
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}$$
   *Ý nghĩa*: Đo lường độ lệch giá thực tế (USD), phạt nặng các bước dự báo có sai số đột biến.

2. **MAE (Mean Absolute Error)**:
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|$$
   *Ý nghĩa*: Độ lệch giá trung bình thực tế (USD), chỉ số trực quan nhất cho chuyên gia tài chính.

3. **MAPE (Mean Absolute Percentage Error)**:
   $$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^N \left| \frac{y_i - \hat{y}_i}{y_i + \epsilon} \right|$$
   *Ý nghĩa*: Tỷ lệ phần trăm sai lệch tương đối, được bảo vệ bằng hằng số $\epsilon = 10^{-8}$ chống chia cho 0.

4. **$R^2$ Score (Coefficient of Determination)**:
   $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
   *Ý nghĩa*: Tỷ lệ phương sai của giá thực tế được giải thích bởi mô hình (giá trị tối đa bằng 1.0).

5. **Directional Accuracy (DA)**:
   $$\text{DA} = \frac{100\%}{N} \sum_{i=1}^N \mathbb{I}\left( \text{sign}(y_i - y_{t, i}) == \text{sign}(\hat{y}_i - y_{t, i}) \right)$$
   *Ý nghĩa*: Tỷ lệ dự đoán đúng xu hướng biến động giá (tăng/giảm) so với phiên gốc $Close(t)$.
