### EDA cơ bản & Tiền xử lý dữ liệu (Xử lý Datetime, Chuyển đổi Cumulative sang Daily, Missing values, Outliers).
### EDA chuyên sâu:
- Trực quan hóa diễn biến chuỗi thời gian toàn cầu.
- Phân rã chuỗi thời gian (Decomposition: Level, Trend, Seasonality, Noise).
- Phân tích chu kỳ tuần và tháng qua Biểu đồ hộp (Day-of-Week & Monthly Boxplot).
- Phân tích hàm tự tương quan ACF & PACF.
- Kiểm định phân phối chuẩn của phần dư (Residuals Normality & Q-Q Plot).
### Kiểm tra tính dừng (Rolling Statistics, Kiểm định ADF Test) & Các kỹ thuật biến đổi làm dừng chuỗi (Sai phân bậc 1, Sai phân mùa vụ, Log scale, Moving Average Smoothing).

## Trích xuất Đặc trưng Kỹ thuật & Thời gian (Bảng Dữ liệu 2D)

### 1. Đặc trưng Thời gian có tính Chu kỳ (Time-based & Cyclical Features)
* **Trích xuất cơ bản:** Tách ngày trong tuần (Day of Week), ngày trong tháng (Day of Month), tháng (Month), quý (Quarter) từ cột Datetime.
* **Cyclical Encoding (Mã hóa chu kỳ):** Sử dụng hàm Sin/Cos để giữ nguyên tính chất tuần hoàn của thời gian (ví dụ: Tháng 12 liền kề Tháng 1).
  * `Month_sin = sin(2 * pi * Month / 12)`
  * `Month_cos = cos(2 * pi * Month / 12)`
* **Sự kiện đặc biệt:** One-hot encoding cho các ngày lễ (Holidays) hoặc sự kiện bất thường trên thị trường.

### 2. Đặc trưng Chuyên ngành / Chỉ báo Kỹ thuật (Domain-Specific Features)
* **Chỉ báo Xu hướng (Trend):** Đường trung bình động hàm mũ (EMA), MACD giúp mô hình nhận diện xu hướng mượt mà hơn giá gốc.
* **Chỉ báo Động lượng (Momentum):** RSI (Chỉ số sức mạnh tương đối) để mô hình nhận biết vùng quá mua (overbought) hoặc quá bán (oversold).
* **Chỉ báo Biến động (Volatility):** Dải băng Bollinger (Bollinger Bands), ATR (Average True Range).
* **Biến đổi Giá (Price Transformations):** Sử dụng Tỷ suất sinh lợi Logarit `Log(P_t / P_t-1)` thay vì giá trị tuyệt đối để giảm nhiễu và chuẩn hóa phân phối.

### 3. Đặc trưng Tĩnh & Siêu dữ liệu (Static Features & Metadata)
* **Phân loại chuỗi (Multi-series Context):** Áp dụng One-hot encoding cho các "Nhóm ngành" (Ngân hàng, Bán lẻ, Công nghệ) nếu dự báo nhiều mã cổ phiếu cùng lúc.
* **Leakage-free Target Encoding:** Mã hóa giá trị trung bình theo nhóm ngành, bắt buộc dùng **Expanding Window** (chỉ tính trung bình đến ngày $t-1$) để tránh lỗi Data Leakage (lấy tương lai dự báo quá khứ).

## Đặc trưng Chuỗi thời gian & Tái cấu trúc Dữ liệu (Dữ liệu Chuỗi 3D)

### 1. Đặc trưng Trễ (Lag Features)
* **Standard Lags (Độ trễ tiêu chuẩn):** Khởi tạo các giá trị $t-1, t-2, t-3$ dựa trên biểu đồ ACF/PACF để bắt động lượng ngắn hạn.
* **Seasonal Lags (Độ trễ mùa vụ):** Khởi tạo thêm các giá trị $t-5$ (chu kỳ 1 tuần giao dịch) hoặc $t-20$ (chu kỳ 1 tháng giao dịch) để ép mô hình học quy luật lặp lại của thị trường.

### 2. Đặc trưng Cửa sổ Trượt lồng ghép (Nested Rolling Window Features)
* **Thống kê mô tả trên cửa sổ trượt:** Tính Mean, Std, Max, Min trên các khung thời gian quá khứ.
* **Nested Windows (Cửa sổ lồng ghép):** Kết hợp đồng thời nhiều khung thời gian (ví dụ: 5 ngày, 20 ngày, 60 ngày) để cung cấp cho mô hình bối cảnh so sánh giữa biến động ngắn hạn, trung hạn và dài hạn.

### 3. QUY TẮC SỐNG CÒN: Anti-Data Leakage (Phòng chống Rò rỉ dữ liệu)
* **Bắt buộc dùng `shift(1)`:** Luôn dịch chuyển dữ liệu về quá khứ 1 bước trước khi tính toán Rolling Window hoặc Lag, đảm bảo tại thời điểm dự đoán $t$, mô hình tuyệt đối không nhìn thấy dữ liệu của ngày $t$.
  * *Code mẫu:* `df['rolling_mean_5'] = df['close'].shift(1).rolling(window=5).mean()`
* **Deseasonalize & Detrend:** Khử xu hướng và tính mùa vụ của chuỗi dữ liệu trước khi đưa vào cắt cửa sổ (tùy chọn theo đặc thù chuỗi).

### 4. Chuẩn hóa & Đóng gói Cấu trúc (Data Scaling & Windowing)
* **Data Scaling (Chuẩn hóa dữ liệu):** Sử dụng MinMaxScaler `[0, 1]` hoặc StandardScaler `[-1, 1]`. 
  * *Lưu ý:* Chỉ gọi `fit()` trên tập Train, sau đó `transform()` lên tập Validation và Test. Tuyệt đối không fit trên toàn bộ tập dữ liệu.
* **Sliding Window Generator:** Cắt trượt dữ liệu bảng 2D thành dạng Tensor 3D với Shape `(Batch_Size, Sequence_Length, Features)` để đáp ứng chuẩn cấu trúc đầu vào của các layer `nn.LSTM`, `nn.BiLSTM`, hoặc `nn.Conv1d` trong PyTorch.