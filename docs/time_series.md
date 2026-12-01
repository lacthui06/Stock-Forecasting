# Quy Trình Phân Tích & Kỹ Nghệ Đặc Trưng Chuỗi Thời Gian (Time-Series Pipeline)

Dữ liệu chuỗi thời gian (Time-Series Data) trong tài chính và dự báo giá chứng khoán có những đặc thù bản chất: tính phụ thuộc thời gian (Temporal Dependency), tính phi dừng (Non-stationarity), tự tương quan (Autocorrelation) và nguy cơ rò rỉ dữ liệu (Data Leakage).

Để đáp ứng tính chuẩn tắc và đồng bộ với `docs/eda.md` và `docs/feature.md`, tài liệu này được cấu trúc thành **2 Phần độc lập**:
- **Phần I: Quy Trình EDA Chuỗi Thời Gian (Time-Series EDA)**
- **Phần II: Quy Trình Kỹ Nghệ Đặc Trưng Chuỗi Thời Gian (Time-Series Feature Engineering)**

Mỗi bước đều tích hợp đầy đủ **Nội dung chi tiết** và **Phân tích 5W1H** (What, Why, Where, When, Which, How).

---

# PHẦN I: QUY TRÌNH EDA CHUỖI THỜI GIAN (TIME-SERIES EDA)

---

## Bước 1. Tiền Xử Lý Thời Gian & Phân Chia Tập Dữ Liệu (Datetime Preprocessing & Time-Based Split)

### Các nội dung chi tiết:
*   **Xử lý trục thời gian:** Chuyển đổi cột ngày tháng sang kiểu dữ liệu `datetime64[ns]`, thiết lập làm index của bảng dữ liệu và sắp xếp thứ tự tăng dần theo thời gian (`sort_index`).
*   **Xử lý lịch giao dịch và ngày nghỉ:** Nhận diện các ngày nghỉ giao dịch (cuối tuần, kỳ nghỉ lễ sàn chứng khoán HOSE). Tuyệt đối không tự ý nội suy sai lệch làm biến dạng bản chất dòng tiền thực tế của thị trường.
*   **Phân chia tập dữ liệu theo thời gian (Time-Based Split):** Chia tập dữ liệu theo thứ tự thời gian tuyến tính với tỷ lệ chuẩn 70% Train, 15% Validation, 15% Test. Tuyệt đối không xáo trộn ngẫu nhiên (Không dùng `shuffle`).
*   **Khóa ranh giới phân vùng (Lock Boundaries):** Đóng băng các mốc ngày bắt đầu và kết thúc của từng phân vùng (`train_end_date`, `val_start_date`, `val_end_date`, `test_start_date`) để ngăn chặn việc dữ liệu tương lai xâm nhập vào tập huấn luyện.

### Phân tích 5W1H:
*   **What (Là gì?):** Quá trình chuẩn hóa định dạng thời gian và phân chia dữ liệu thành các tập Train/Val/Test theo thứ tự thời gian tuyến tính nghiêm ngặt.
*   **Why (Tại sao cần làm?):** Dữ liệu tài chính có tính nhân quả (Causality) theo một chiều thời gian. Nếu áp dụng chia ngẫu nhiên (random shuffle) như dữ liệu bảng thông thường sẽ gây ra rò rỉ dữ liệu trầm trọng (Data Leakage) — mô hình dùng thông tin của ngày mai để dự báo hôm nay, dẫn đến kết quả thực nghiệm hoàn hảo giả tạo nhưng thất bại hoàn toàn trong giao dịch thực tế.
*   **Where (Thực hiện ở đâu?):** Thực hiện trên toàn bộ DataFrame thô ngay tại điểm nạp dữ liệu đầu vào của pipeline.
*   **When (Khi nào thực hiện?):** Bước đầu tiên trong toàn bộ pipeline, trước khi thực hiện bất kỳ phân tích khám phá hay tiền xử lý nào khác.
*   **Which (Sử dụng công cụ/hàm nào?):** `pd.to_datetime()`, `.sort_values('Date')`, `df.set_index('Date')`, phân tách chỉ số theo tỷ lệ thời gian `iloc[:split_idx]`.
*   **How (Thực hiện như thế nào?):** Chuyển đổi cột Date thành kiểu datetime; sắp xếp tăng dần theo thời gian; xác định 2 điểm chia thời gian để tách 70% đầu cho Train, 15% tiếp theo cho Val, 15% cuối cho Test; ghi nhận và lưu trữ các mốc thời gian biên vào tài liệu dự án.

---

## Bước 2. Phân Tích Tính Dừng & Các Kỹ Thuật Làm Dừng Chuỗi (Stationarity Analysis & Transformations)

### Các nội dung chi tiết:
*   **Kiểm tra thống kê trượt (Rolling Statistics):** Tính toán và trực quan hóa đường trung bình trượt (Rolling Mean) và độ lệch chuẩn trượt (Rolling Std) trên các khung thời gian (ví dụ 20 ngày, 60 ngày) để quan sát sự trôi dạt của kỳ vọng và phương sai theo thời gian.
*   **Kiểm định nghiệm đơn vị (Unit Root Tests):**
    *   **Augmented Dickey-Fuller (ADF Test):** Giả thuyết vô hiệu $H_0$ là chuỗi chứa nghiệm đơn vị (phi dừng). Bác bỏ $H_0$ khi $p\text{-value} < 0.05$ (kết luận chuỗi dừng).
    *   **KPSS Test (Kwiatkowski-Phillips-Schmidt-Shin):** Giả thuyết vô hiệu $H_0$ là chuỗi có tính dừng. Bác bỏ $H_0$ khi $p\text{-value} < 0.05$ (kết luận chuỗi phi dừng).
*   **Các kỹ thuật làm dừng chuỗi:**
    *   **Tỷ suất sinh lợi Logarit (Log Return):** $r_t = \ln(P_t / P_{t-1}) = \ln(P_t) - \ln(P_{t-1})$, loại bỏ xu hướng giá dài hạn và đưa phương sai về trạng thái ổn định.
    *   **Sai phân bậc 1 (First-Order Differencing):** $\Delta P_t = P_t - P_{t-1}$.
    *   **Sai phân mùa vụ (Seasonal Differencing):** $\Delta_s P_t = P_t - P_{t-s}$ (loại bỏ chu kỳ lặp lại theo tuần hoặc tháng).

### Phân tích 5W1H:
*   **What (Là gì?):** Quá trình kiểm định xem các thuộc tính thống kê (trung bình, phương sai, hiệp phương sai) của chuỗi có bất biến theo thời gian hay không và thực hiện các phép biến đổi toán học để đưa chuỗi về trạng thái dừng (Stationary).
*   **Why (Tại sao cần làm?):** Chuỗi giá đóng cửa tài chính thô hầu như luôn có xu hướng tăng/giảm mạnh (Non-stationary), dẫn đến hiện tượng "hồi quy giả mạo" (Spurious Regression). Mạng nơ-ron học sâu không thể khái quát hóa ra ngoài miền giá trị tuyệt đối đã thấy trong tập Train nếu chuỗi giá trôi dạt liên tục. Biến đổi làm dừng giúp mô hình học các quy luật tương đối ổn định.
*   **Where (Thực hiện ở đâu?):** Thực hiện trên chuỗi giá đóng cửa (`Close`) và các chuỗi chỉ báo trong tập huấn luyện (Train set).
*   **When (Khi nào thực hiện?):** Trong bước phân tích khám phá chuỗi thời gian chuyên sâu (EDA).
*   **Which (Sử dụng công cụ/hàm nào?):** `statsmodels.tsa.stattools.adfuller` (ADF Test), `statsmodels.tsa.stattools.kpss` (KPSS Test), hàm toán học `np.log()`, hàm Pandas `.pct_change()`, `.diff()`.
*   **How (Thực hiện như thế nào?):** Thực hiện kiểm định ADF và KPSS trên chuỗi giá gốc; nếu không dừng ($p \ge 0.05$ ở ADF), biến đổi dữ liệu thành Log Return $r_t = \ln(Close_t) - \ln(Close_{t-1})$; thực hiện lại kiểm định nghiệm đơn vị trên $r_t$ để đảm bảo $p < 0.01$ (chuỗi dừng vững chắc) trước khi đưa vào mô hình.

---

## Bước 3. Phân Rã Chuỗi, Tự Tương Quan & Hiệu Ứng Lịch (Decomposition, Autocorrelation & Calendar Effects)

### Các nội dung chi tiết:
*   **Phân rã chuỗi thời gian (Decomposition):** Tách chuỗi thời gian thành 4 thành phần cấu thành độc lập:
    *   **Level (Mức cơ sở):** Mức giá trị bình quân của chuỗi.
    *   **Trend (Xu hướng):** Xu hướng tăng hoặc giảm trong dài hạn.
    *   **Seasonality (Mùa vụ):** Các quy luật dao động có tính chu kỳ tuần hoàn lặp lại.
    *   **Noise / Residual (Nhiễu ngẫu nhiên):** Phần biến động bất thường còn lại không thể giải thích bằng xu hướng hay mùa vụ.
*   **Phân tích tự tương quan (ACF & PACF):**
    *   **Hàm tự tương quan toàn phần (ACF):** Đo lường mức độ tương quan tuyến tính giữa $y_t$ và $y_{t-k}$ qua tất cả các bước trung gian.
    *   **Hàm tự tương quan riêng phần (PACF):** Đo lường mối liên hệ trực tiếp giữa $y_t$ và $y_{t-k}$ sau khi đã loại trừ ảnh hưởng của các bước trễ ở giữa.
*   **Phân tích hiệu ứng lịch (Calendar Effects) qua Biểu đồ hộp (Boxplots):**
    *   **Day-of-Week Effect:** Khảo sát phân phối lợi suất từ Thứ 2 đến Thứ 6 để kiểm tra hiệu ứng đầu tuần/cuối tuần.
    *   **Monthly Effect:** Khảo sát phân phối lợi suất từ Tháng 1 đến Tháng 12 để kiểm tra hiệu ứng tháng Giêng hoặc mùa công bố báo cáo kết quả kinh doanh.
*   **Phân tích cụm biến động (Volatility Clustering) & Phần dư:** Hiện tượng các phiên biến động mạnh thường tụ tập thành cụm theo thời gian (đặc tính ARCH/GARCH).

### Phân tích 5W1H:
*   **What (Là gì?):** Khảo sát cấu trúc dao động nội tại của chuỗi thời gian nhằm phát hiện tính chu kỳ, mức độ quán tính quá khứ và các mẫu quy luật theo lịch giao dịch.
*   **Why (Tại sao cần làm?):** Cung cấp cơ sở khoa học để lựa chọn độ dài cửa sổ trượt (Lookback Window $L$) và cấu hình các độ trễ (Lags). Ví dụ: PACF cắt nhanh sau 1-2 phiên giải thích vì sao chọn lookback ngắn ($L \approx 5$) tối ưu khi dự báo 1 ngày; trong khi các chu kỳ tuần ($t-5$) hoặc tháng ($t-20$) gợi ý các đặc trưng thời gian hữu ích.
*   **Where (Thực hiện ở đâu?):** Khảo sát trên dữ liệu của tập Train.
*   **When (Khi nào thực hiện?):** Trong giai đoạn EDA chuỗi thời gian chuyên sâu.
*   **Which (Sử dụng công cụ/hàm nào?):** `statsmodels.tsa.seasonal.seasonal_decompose`, `statsmodels.graphics.tsaplots.plot_acf`, `plot_pacf`, `sns.boxplot`, `scipy.stats.probplot` (Q-Q Plot).
*   **How (Thực hiện như thế nào?):** Gọi hàm `seasonal_decompose` với mô hình cộng hoặc nhân; vẽ biểu đồ ACF/PACF từ 1 đến 40 độ trễ kèm dải tin cậy 95%; vẽ biểu đồ hộp phân vị (Boxplot) nhóm theo Thứ trong tuần và Tháng trong năm để đánh giá sự khác biệt về trung vị và độ phân tán.

---

# PHẦN II: QUY TRÌNH FEATURE ENGINEERING CHUỖI THỜI GIAN (TIME-SERIES FEATURE ENGINEERING)

---

## Bước 1. Xử Lý Giá Trị Thiếu Theo Chuỗi Thời Gian (Handling Time-Series Missing Values)

### Các nội dung chi tiết:
*   **Đặc thù khuyết thiếu trong chuỗi thời gian:** Khác với dữ liệu bảng độc lập, dữ liệu chuỗi thời gian có thứ tự trước sau. Không thể điền giá trị trung bình toàn cục (Global Mean) vì sẽ gây rò rỉ dữ liệu tương lai.
*   **Phương pháp Forward Fill (`ffill`):** Điền giá trị khuyết bằng giá trị hợp lệ gần nhất trong quá khứ (giả định giá thị trường giữ nguyên từ phiên trước).
*   **Phương pháp Backward Fill (`bfill`):** Chỉ dùng cục bộ cho các ô trống ở đầu chuỗi (nếu có).
*   **Nội suy nội phiên (Time Interpolation):** Chỉ áp dụng nội suy tuyến tính cục bộ trong cùng một ngày nếu thu thập dữ liệu tần suất cao (Intraday), không nội suy xuyên qua các kỳ nghỉ giao dịch dài ngày.

### Phân tích 5W1H:
*   **What (Là gì?):** Quá trình phát hiện và xử lý các ô trống dữ liệu trong chuỗi thời gian mà không làm sai lệch bản chất thời gian.
*   **Why (Tại sao cần làm?):** Các thuật toán học sâu và mô hình hồi quy sẽ bị lỗi NaN trong quá trình tính gradient nếu dữ liệu đầu vào chứa giá trị khuyết. Đồng thời, điền sai phương pháp (như dùng mean tương lai) sẽ gây Data Leakage.
*   **Where (Thực hiện ở đâu?):** Trên từng tập dữ liệu Train, Validation, Test sau khi đã tách tập độc lập.
*   **When (Khi nào thực hiện?):** Bước đầu tiên của giai đoạn Feature Engineering.
*   **Which (Sử dụng công cụ/hàm nào?):** Pandas `.ffill()`, `.bfill()`, `.interpolate(method='time')`.
*   **How (Thực hiện như thế nào?):** Kiểm tra số lượng missing trên từng cột bằng `.isna().sum()`; áp dụng `.ffill()` để kế thừa giá trị quá khứ gần nhất; nếu vẫn còn ở đầu chuỗi thì dùng `.bfill()` hoặc cắt bỏ các dòng đầu.

---

## Bước 2. Xử Lý Ngoại Lệ & Quy Tắc Chống Rò Rỉ Dữ Liệu (Handling Outliers & Anti-Data Leakage Protocol)

### Các nội dung chi tiết:
*   **Nhận diện ngoại lệ tài chính:** Phân biệt giữa các cú sốc thị trường thực tế (Black Swan, công bố kết quả kinh doanh) và lỗi nhập liệu (giá âm, $Low > High$).
*   **Phương pháp giới hạn biên (Winsorization/Capping):** Giới hạn biên trên/dưới dựa trên phân vị $99\%$ và $1\%$ của riêng tập Train để tránh làm mất mát tính liên tục của chuỗi thời gian.
*   **Biến đổi nén phân phối (Log Transformation):** Sử dụng Log Return để nén tự nhiên các bước nhảy giá lớn, đưa phân phối về gần dạng đối xứng.
*   **QUY TẮC SỐNG CÒN: Anti-Data Leakage Protocol (Phòng chống Rò rỉ Dữ liệu):**
    *   **Bắt buộc dùng `shift(1)`:** Mọi phép tính Rolling Window hoặc Lag tại thời điểm $t$ phải được dịch chuyển về quá khứ tối thiểu 1 bước, đảm bảo giá trị tại ngày $t$ hoàn toàn không tham gia vào quá trình tính đặc trưng của ngày $t$:
        ```python
        df['rolling_mean_5'] = df['close'].shift(1).rolling(window=5).mean()
        ```
    *   **Không xóa dòng tùy tiện (No Random Dropping):** Trong chuỗi thời gian, việc xóa một dòng ở giữa sẽ làm đứt gãy bước thời gian ($\Delta t$ không đều). Do đó ưu tiên dùng Capping hoặc Log Transform thay vì xóa dòng.

### Phân tích 5W1H:
*   **What (Là gì?):** Quá trình xử lý các bước nhảy giá cực đoan và thiết lập rào chắn toán học ngăn ngừa tuyệt đối việc lộ thông tin tương lai.
*   **Why (Tại sao cần làm?):** Outliers cực đoan có thể làm bùng nổ gradient trong mạng nơ-ron LSTM/CNN. Nếu tính đặc trưng trượt mà không `shift(1)`, mô hình sẽ học vẹt kết quả của chính ngày cần dự đoán (Lookahead Bias), dẫn đến mô hình hoạt động vô giá trị trong thực tế.
*   **Where (Thực hiện ở đâu?):** Áp dụng trên toàn bộ các chuỗi số liệu đầu vào.
*   **When (Khi nào thực hiện?):** Ngay sau khi đã làm sạch missing values.
*   **Which (Sử dụng công cụ/hàm nào?):** Pandas `.shift(1)`, `np.log()`, `scipy.stats.mstats.winsorize`, `np.clip()`.
*   **How (Thực hiện như thế nào?):** Đo ngưỡng phân vị $1\%$ và $99\%$ trên tập Train; dùng `np.clip()` để chặn giá trị trên các tập Val/Test theo ngưỡng đã đóng băng từ Train; luôn đặt `.shift(1)` trước mọi hàm `.rolling()`.

---

## Bước 3. Mã Hóa Biến Phân Loại & Chu Kỳ Thời Gian (Categorical & Cyclical Sin/Cos Encoding)

### Các nội dung chi tiết:
*   **Trích xuất đặc trưng lịch:** Tách ngày trong tuần (`dayofweek` từ 0-4), ngày trong tháng (`day` từ 1-31), tháng (`month` từ 1-12), quý (`quarter` từ 1-4).
*   **Mã hóa chu kỳ lượng giác (Cyclical Sin/Cos Encoding):** Bảo toàn tính liên tục tuần hoàn của thời gian (ví dụ: Tháng 12 liền kề Tháng 1, Thứ 6 liền kề Thứ 2 tuần sau):
    *   $Month_{sin} = \sin\left(\frac{2\pi \cdot Month}{12}\right)$, $Month_{cos} = \cos\left(\frac{2\pi \cdot Month}{12}\right)$
    *   $DayOfWeek_{sin} = \sin\left(\frac{2\pi \cdot DayOfWeek}{5}\right)$, $DayOfWeek_{cos} = \cos\left(\frac{2\pi \cdot DayOfWeek}{5}\right)$
*   **Mã hóa phân loại tĩnh (Static Categorical Encoding):** Áp dụng One-Hot Encoding hoặc Target Encoding (phải dùng Expanding Window) cho nhóm ngành (Sector) nếu bài toán dự báo đa mã cổ phiếu.

### Phân tích 5W1H:
*   **What (Là gì?):** Việc chuyển đổi các biến thời gian dạng số thứ tự (1, 2, ..., 12) thành tọa độ hình học trên đường tròn đơn vị $(sin, cos)$ và mã hóa các nhãn phân loại danh mục.
*   **Why (Tại sao cần làm?):** Nếu giữ nguyên số nguyên (Tháng 1 đến Tháng 12), mô hình học máy sẽ hiểu nhầm khoảng cách giữa Tháng 12 và Tháng 1 là $11$ đơn vị thay vì liền kề nhau ($1$ tháng). Mã hóa Sin/Cos giúp mô hình nắm bắt bản chất tuần hoàn vô tận của thời gian.
*   **Where (Thực hiện ở đâu?):** Trên các cột thuộc tính ngày tháng trích xuất từ Datetime index.
*   **When (Khi nào thực hiện?):** Trước khi tính toán các đặc trưng kỹ thuật và trượt cửa sổ.
*   **Which (Sử dụng công cụ/hàm nào?):** `np.sin()`, `np.cos()`, `pd.get_dummies()`.
*   **How (Thực hiện như thế nào?):** Áp dụng công thức $2\pi \times value / period$; tạo ra cặp thuộc tính $(\sin, \cos)$ thay thế cho cột số nguyên ban đầu.

---

## Bước 4. Biến Đổi Giá & Chuẩn Hóa Dữ Liệu Đóng Băng (Transformations & Train-Only Scaling)

### Các nội dung chi tiết:
*   **Biến đổi giá thành tỷ suất sinh lợi:** Chuyển đổi chuỗi giá đóng cửa tuyệt đối $P_t$ sang Log Return $r_t = \ln(P_t) - \ln(P_{t-1})$ để triệt tiêu xu hướng trôi dạt.
*   **Chuẩn hóa dữ liệu đóng băng (Train-Only Scaling):**
    *   **MinMaxScaler:** Đưa giá trị về đoạn $[0, 1]$ (hoặc $[-1, 1]$), phù hợp với miền giá trị của các hàm kích hoạt Sigmoid và Tanh trong mạng LSTM.
    *   **StandardScaler:** Chuẩn hóa về trung bình bằng 0, độ lệch chuẩn bằng 1, thích hợp cho Linear Regression và CNN.
*   **Đóng băng tham số (Parameter Freezing):** Tham số `min_`, `scale_`, `mean_`, `std_` CHỈ được học từ tập Train, sau đó khóa lại và ghi vào artifact (ví dụ `scaler.json`). Tuyệt đối không fit lại trên Validation hay Test.

### Phân tích 5W1H:
*   **What (Là gì?):** Quá trình biến đổi thang đo của các thuộc tính số về cùng một khoảng giá trị tiêu chuẩn bằng các tham số ước lượng độc quyền từ tập Train.
*   **Why (Tại sao cần làm?):** Mạng nơ-ron học sâu sử dụng giải thuật tối ưu hóa Gradient Descent. Nếu thang đo giữa các biến chênh lệch quá lớn (ví dụ Khối lượng hàng chục triệu cổ phiếu vs Giá hàng chục nghìn VND), bề mặt hàm mất mát sẽ bị méo mó khiến mô hình hội tụ rất chậm hoặc bùng nổ gradient. Đồng thời, việc fit scaler trên Val/Test là lỗi rò rỉ dữ liệu kinh điển.
*   **Where (Thực hiện ở đâu?):** Thực hiện trên tất cả các cột đặc trưng số đầu vào.
*   **When (Khi nào thực hiện?):** Sau khi đã tạo xong các đặc trưng kỹ thuật và trước khi cắt cửa sổ 3D.
*   **Which (Sử dụng công cụ/hàm nào?):** `sklearn.preprocessing.MinMaxScaler`, `StandardScaler`, hàm chuyển đổi JSON `json.dump()`.
*   **How (Thực hiện như thế nào?):** Gọi `scaler.fit(X_train)`; lưu tham số `min_` và `scale_` ra file `scaler.json`; áp dụng `scaler.transform(X_train)`, `scaler.transform(X_val)`, `scaler.transform(X_test)`.

---

## Bước 5. Tạo Đặc Trưng Mới: Độ Trễ, Cửa Sổ Trượt & Chỉ Báo Chuyên Ngành (Feature Creation)

### Các nội dung chi tiết:
*   **Đặc trưng trễ (Lag Features):**
    *   **Standard Lags:** $t-1, t-2, t-3$ nắm bắt động lượng ngắn hạn (dựa trên PACF).
    *   **Seasonal Lags:** $t-5$ (1 tuần giao dịch gồm 5 phiên) hoặc $t-20$ (1 tháng giao dịch gồm 20 phiên) để mô hình học quy luật lặp lại theo chu kỳ.
*   **Đặc trưng cửa sổ trượt lồng ghép (Nested Rolling Windows):**
    *   Tính toán Mean, Std, Max, Min trên các cửa sổ quá khứ lồng ghép: 5 ngày (ngắn hạn), 20 ngày (trung hạn) và 60 ngày (dài hạn).
*   **Chỉ báo kỹ thuật chuyên ngành tài chính (Domain-Specific Indicators):**
    *   **Đặc trưng nến:** Thân nến $IntradayBody = (Close - Open) / Open$, Biên độ nến $IntradaySpread = (High - Low) / Open$.
    *   **Động lượng:** RSI 14 phiên chuẩn hóa về $[0, 1]$, MACD.
    *   **Xu hướng & Dòng tiền:** Khoảng cách tới đường MA20 $TrendDist_{MA20} = (Close - MA_{20}) / MA_{20}$, Tỷ lệ khối lượng $VolumeRatio = Volume / Volume_{MA20}$.

### Phân tích 5W1H:
*   **What (Là gì?):** Việc thiết kế và sinh mới các thuộc tính mang tính chất động lực học thị trường từ dữ liệu OHLCV thô và dữ liệu quá khứ.
*   **Why (Tại sao cần làm?):** Cung cấp các góc nhìn đa chiều về thị trường (quán tính quá khứ qua Lag, xu hướng qua Rolling Mean, biến động rủi ro qua Rolling Std, áp lực giao dịch qua RSI và Volume Ratio) giúp mạng học sâu giải mã được các quy luật phi tuyến tính phức tạp.
*   **Where (Thực hiện ở đâu?):** Trên DataFrame 2D trước khi đóng gói thành tensor 3D.
*   **When (Khi nào thực hiện?):** Giai đoạn trung tâm của Feature Engineering.
*   **Which (Sử dụng công cụ/hàm nào?):** Thư viện `ta`, `pandas_ta`, biểu thức vector hóa Pandas `.shift()`, `.rolling()`.
*   **How (Thực hiện như thế nào?):** Tạo cột lag bằng `df['close'].shift(k)`; tạo cột rolling bằng `df['close'].shift(1).rolling(w).mean()`; tính toán các chỉ báo nến nội ngày và động lượng kỹ thuật.

---

## Bước 6. Lựa Chọn Đặc Trưng & Đóng Gói Tensor Cửa Sổ Trượt 3D (Feature Selection & 3D Windowing)

### Các nội dung chi tiết:
*   **Lựa chọn đặc trưng (Feature Selection & Ablation Study):**
    *   **Khử đa cộng tuyến (Multicollinearity Removal):** Loại bỏ bớt các đặc trưng có hệ số tương quan chéo quá cao ($|r| > 0.85$) như MA5, MA10, MA20 đi kèm nhau; chỉ giữ lại các đặc trưng đại diện trực giao (Orthogonal Features).
    *   **Thực nghiệm tinh lọc đặc trưng (Feature Selection):** Từ tập chỉ báo mở rộng, rút gọn còn 4 đặc trưng định lượng trực giao dừng $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`), trong đó cấu hình đơn biến `1F` (`log_return`) là đầu vào chính thức cho DL nhằm đảm bảo độ ổn định và giảm overfitting.
*   **Thuật toán cắt cửa sổ trượt (Sliding Window Generator):**
    *   **Cấu trúc Tensor 3D:** Chuyển đổi dữ liệu bảng 2D $(N, F)$ thành Tensor chuỗi 3D có Shape chuẩn:
        $$\mathbf{X} \in \mathbb{R}^{B \times L \times F}$$
        *   $B$ (Batch Size hoặc tổng số lượng cửa sổ mẫu).
        *   $L$ (Lookback Window / Sequence Length - số phiên nhìn lại quá khứ, cố định $L = 5$ ngày giao dịch cho `CTR.VN`).
        *   $F$ (Features - số lượng đặc trưng đầu vào tại mỗi bước thời gian).
    *   **Hai chiến lược phân vùng cửa sổ trượt:**
        1.  **Single-Split Windows (Phân vùng cố định 70/15/15):** Áp dụng trên toàn bộ chuỗi `CTR.VN`, cắt thành 3 tập độc lập: Train (866 phiên), Validation (185 phiên), Test (187 phiên) phục vụ phát triển và so sánh mô hình cơ sở.
        2.  **Expanding Window Walk-Forward CV & Pure Holdout Test (Cửa sổ mở rộng & Kiểm định mù):**
            *   **Pure Holdout Test (Khối Đỏ):** Niêm phong 15% chuỗi dữ liệu cuối cùng, tuyệt đối không dùng trong quá trình tuning hay huấn luyện.
            *   **Development Folds (Cửa sổ mở rộng - Expanding):** Fold 1 (Train 0->600 phiên -> Val 150 phiên) -> Fold 2 (Train 0->750 phiên -> Val 150 phiên) -> Fold 3 (Train 0->900 phiên -> Val 151 phiên).
            *   **2 Chiến lược học sâu:** Đối đầu thực nghiệm giữa **TH1: Cold Start** (khởi tạo lại model mới mỗi Fold) và **TH2: Warm Start** (mô hình kế thừa trọng số liên tục $W_0 \to W_1 \to W_2 \to W_3$ qua gradient descent) để đo lường năng lực tích lũy tri thức so với hiện tượng quên lãng tai hại (Catastrophic Forgetting).
*   **Cấu trúc biến mục tiêu dự báo đa bước (Multi-Step Horizon):**
    *   Nhãn mục tiêu $\mathbf{Y}$ dạng vector dự báo $H$ phiên tiếp theo ($H \in \{1, 5, 7\}$):
        $$\mathbf{Y}_t = [y_{t+1}, y_{t+2}, \dots, y_{t+H}] \in \mathbb{R}^{B \times H}$$
        *   $H = 1$: Dự báo 1 phiên kế tiếp.
        *   $H = 5$: Dự báo đa bước 5 phiên (1 tuần giao dịch).
        *   $H = 7$: Dự báo đa bước 7 phiên kế tiếp.
*   **Nghịch đảo chuẩn hóa (Inverse Scaling):** Khôi phục giá trị dự báo từ không gian chuẩn hóa $[0, 1]$ về giá trị thực tế (VND) để tính toán sai số kinh tế lượng chuẩn (RMSE, MAE, MAPE, $R^2$, Directional Accuracy).

### Phân tích 5W1H:
*   **What (Là gì?):** Bước cuối cùng tinh lọc tập đặc trưng tối ưu và tái cấu trúc dữ liệu thành các khối Tensor 3D $(Batch\_Size, Lookback, Features)$ và ma trận nhãn mục tiêu $(Batch\_Size, Horizon)$ theo cả 2 chế độ: 1 Split chuẩn và Nhiều Fold trượt (Rolling CV) sẵn sàng đưa vào mô hình học sâu PyTorch.
*   **Why (Tại sao cần làm?):** Giảm số lượng đặc trưng thừa giúp mô hình tránh hiện tượng quá khớp (Curse of Dimensionality); cấu trúc Tensor 3D là yêu cầu bắt buộc của PyTorch `nn.LSTM` và `nn.Conv1d`. Đồng thời, đánh giá qua nhiều Fold trượt giúp chứng minh mô hình không bị overfit vào một giai đoạn thị trường đơn lẻ.
*   **Where (Thực hiện ở đâu?):** Trong lớp dữ liệu PyTorch `StockDataset`, `DataLoader`, và module `src/datasets/windows.py`, `src/rolling_pipeline.py`.
*   **When (Khi nào thực hiện?):** Bước hoàn thiện cuối cùng của pipeline tiền xử lý ngay trước khi nạp batch vào vòng lặp huấn luyện (Training Loop).
*   **Which (Sử dụng công cụ/hàm nào?):** Ma trận tương quan `.corr()`, `numpy.lib.stride_tricks.sliding_window_view`, `make_windows`, `select_fold`, PyTorch `torch.tensor`, `torch.utils.data.Dataset`, `torch.utils.data.DataLoader`.
*   **How (Thực hiện như thế nào?):** Lọc bỏ các biến tương quan cao; thực hiện cắt trượt với bước nhảy step=1: lát đầu vào $X_i = data[i : i + L]$ và nhãn $Y_i = target[i + L : i + L + H]$; đóng gói thành `StockDataset`; thiết lập DataLoader nạp batch vào mô hình; cài đặt hàm `inverse_transform` để đổi giá trị dự báo sang giá trị VND thực tế; chạy kiểm chứng đa fold trên các khung thời gian trượt.
