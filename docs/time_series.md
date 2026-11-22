# Quy Trình Phân Tích & Kỹ Nghệ Đặc Trưng Chuỗi Thời Gian (Time-Series Pipeline)

Dữ liệu chuỗi thời gian (Time-Series Data) trong lĩnh vực tài chính và dự báo giá cổ phiếu mang những đặc thù bản chất: tính phụ thuộc thời gian (Temporal Dependency), tính phi dừng (Non-stationarity), tự tương quan (Autocorrelation) và rủi ro rò rỉ dữ liệu (Data Leakage). 

Tài liệu này chuẩn hóa quy trình phân tích và xử lý chuỗi thời gian qua 6 bước cốt lõi, tích hợp phân tích 5W1H chi tiết tương thích hoàn toàn với chuẩn mực kỹ thuật tại `docs/eda.md` và `docs/feature.md`.

---

## Bước 1. Tiền Xử Lý Thời Gian & Phân Chia Tập Dữ Liệu (Datetime Preprocessing & Time-Based Split)

### Các nội dung chi tiết:
*   **Xử lý trục thời gian:** Chuyển đổi cột ngày tháng sang kiểu dữ liệu `datetime64[ns]`, thiết lập làm index của bảng dữ liệu và sắp xếp thứ tự tăng dần theo thời gian (`sort_index`).
*   **Xử lý lịch giao dịch và ngày nghỉ:** Nhận diện các ngày nghỉ giao dịch (cuối tuần, kỳ nghỉ lễ sàn chứng khoán NASDAQ). Tuyệt đối không tự ý nội suy sai lệch làm biến dạng bản chất dòng tiền thực tế của thị trường.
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

## Bước 4. Thiết Kế Đặc Trưng Bảng 2D (2D Tabular & Domain-Specific Feature Engineering)

### Các nội dung chi tiết:
*   **Đặc trưng thời gian có tính chu kỳ (Cyclical Features):**
    *   Trích xuất thuộc tính lịch: Thứ trong tuần (`dayofweek`), ngày trong tháng (`day`), tháng (`month`), quý (`quarter`).
    *   **Mã hóa lượng giác chu kỳ (Cyclical Sin/Cos Encoding):** Bảo toàn tính liên tục tuần hoàn của thời gian (ví dụ: Tháng 12 liền kề Tháng 1):
        *   $Month_{sin} = \sin(2\pi \cdot Month / 12)$
        *   $Month_{cos} = \cos(2\pi \cdot Month / 12)$
        *   $DayOfWeek_{sin} = \sin(2\pi \cdot DayOfWeek / 5)$
        *   $DayOfWeek_{cos} = \cos(2\pi \cdot DayOfWeek / 5)$
*   **Đặc trưng chuyên ngành tài chính & Chỉ báo kỹ thuật (Domain-Specific Indicators):**
    *   **Đặc trưng nến nội ngày:** Thân nến $IntradayBody = (Close - Open) / Open$, Biên độ dao động $IntradaySpread = (High - Low) / Open$.
    *   **Động lượng (Momentum):** RSI 14 phiên đưa về khoảng chuẩn hóa `[0, 1]`, MACD (đường tín hiệu và histogram).
    *   **Xu hướng (Trend):** Khoảng cách tới đường trung bình động $TrendDist_{MA20} = (Close - MA_{20}) / MA_{20}$, EMA.
    *   **Khối lượng & Biến động:** Tỷ lệ khối lượng $VolumeRatio = Volume / Volume_{MA20}$, Dải Bollinger Bands, ATR (Average True Range).
*   **Đặc trưng ngữ cảnh & Siêu dữ liệu (Metadata / Context):** Phân loại ngành hoặc nhóm cổ phiếu khi xây dựng mô hình dự báo đa chuỗi (Multi-series).

### Phân tích 5W1H:
*   **What (Là gì?):** Việc tính toán, biến đổi và sinh mới các thuộc tính mang tính nghiệp vụ tài chính và mã hóa chu kỳ lịch trên bảng dữ liệu 2D dạng `(Số_phiên, Số_đặc_trưng)`.
*   **Why (Tại sao cần làm?):** Dãy số giá đơn lẻ không phản ánh đủ bối cảnh thị trường. Các chỉ báo kỹ thuật cung cấp thông tin trực giao về áp lực mua/bán (RSI), xung lực biến động nội phiên (Body, Spread), độ lệch xu hướng dài hạn (MA) và dòng tiền giao dịch (Volume Ratio), giúp mô hình nắm bắt động thái thị trường đa chiều hơn.
*   **Where (Thực hiện ở đâu?):** Tạo trực tiếp trên DataFrame 2D sau khi đã làm sạch dữ liệu.
*   **When (Khi nào thực hiện?):** Trong giai đoạn Feature Engineering, trước khi đóng gói thành cửa sổ trượt.
*   **Which (Sử dụng công cụ/hàm nào?):** Thư viện `ta`, `pandas_ta`, hoặc các biểu thức tính toán vector hóa bằng Pandas và NumPy.
*   **How (Thực hiện như thế nào?):** Viết hàm tính toán vector hóa các chỉ báo; chọn lọc các đặc trưng độc lập (loại bỏ biến đa cộng tuyến); áp dụng hàm sin/cos cho các biến chu kỳ ngày/tháng để chuyển đổi thành cặp tọa độ liên tục trên đường tròn đơn vị.

---

## Bước 5. Thiết Kế Đặc Trưng Độ Trễ, Cửa Sổ Trượt & Phòng Chống Rò Rỉ Dữ Liệu (Lags, Nested Windows & Anti-Data Leakage)

### Các nội dung chi tiết:
*   **Đặc trưng trễ (Lag Features):**
    *   **Standard Lags (Độ trễ tiêu chuẩn):** $t-1, t-2, t-3$ nắm bắt động lượng quán tính ngắn hạn (dựa trên điểm cắt PACF).
    *   **Seasonal Lags (Độ trễ mùa vụ):** $t-5$ (1 tuần giao dịch gồm 5 phiên) hoặc $t-20$ (1 tháng giao dịch gồm 20 phiên) giúp mô hình học quy luật lặp lại theo chu kỳ.
*   **Đặc trưng cửa sổ trượt lồng ghép (Nested Rolling Windows):**
    *   **Thống kê mô tả trên cửa sổ trượt:** Tính Mean, Std, Max, Min trên các cửa sổ quá khứ.
    *   **Cửa sổ lồng ghép (Nested Windows):** Kết hợp đồng thời nhiều khung thời gian (5 ngày, 20 ngày, 60 ngày) để cung cấp cho mô hình bối cảnh đối chiếu giữa biến động ngắn hạn, trung hạn và dài hạn.
*   **QUY TẮC SỐNG CÒN: Anti-Data Leakage Protocol (Phòng chống Rò rỉ Dữ liệu):**
    *   **Bắt buộc dùng `shift(1)`:** Mọi phép tính Rolling Window hoặc Lag tại thời điểm $t$ phải được dịch chuyển về quá khứ tối thiểu 1 bước, đảm bảo giá trị tại ngày $t$ hoàn toàn không tham gia vào quá trình tính đặc trưng của ngày $t$:
        ```python
        df['rolling_mean_5'] = df['close'].shift(1).rolling(window=5).mean()
        ```
    *   **Đóng băng Scaler (Train-Only Fit):** Bộ chuẩn hóa (Scaler) CHỈ được `fit()` trên tập Train, sau đó khóa các tham số (`min_`, `scale_`, `mean_`, `std_`) để áp dụng `transform()` cho tập Validation và Test. Tuyệt đối không fit lại trên toàn bộ tập dữ liệu.

### Phân tích 5W1H:
*   **What (Là gì?):** Việc bổ sung các giá trị trễ lịch sử và các chỉ số thống kê trượt đa khung thời gian, kết hợp kỷ luật toán học tuyệt đối ngăn chặn hiện tượng nhìn trước tương lai.
*   **Why (Tại sao cần làm?):** Dữ liệu chuỗi thời gian chịu ảnh hưởng lớn từ quán tính quá khứ. Nếu tính rolling mà không `shift(1)`, đặc trưng đầu vào sẽ chứa ngay kết quả của ngày cần dự báo, dẫn đến Lookahead Bias (rò rỉ dữ liệu). Khi kiểm tra bằng backtesting hoặc dữ liệu thực tế, mô hình sẽ hoàn toàn mất khả năng dự báo.
*   **Where (Thực hiện ở đâu?):** Áp dụng độc lập trên từng tập dữ liệu Train, Validation, Test thông qua module Feature Engineering.
*   **When (Khi nào thực hiện?):** Trong bước thiết kế đặc trưng chuỗi thời gian, ngay trước khi đóng gói thành tensor cửa sổ 3D.
*   **Which (Sử dụng công cụ/hàm nào?):** Hàm Pandas `.shift(1)`, `.rolling(window=k).mean()`, `.rolling(window=k).std()`, `sklearn.preprocessing.MinMaxScaler`.
*   **How (Thực hiện như thế nào?):** Luôn gắn `.shift(1)` trước mọi lời gọi hàm `.rolling()`; khởi tạo `MinMaxScaler`, chỉ gọi `.fit()` trên tập Train, lưu các giá trị tham số đóng băng vào file `scaler.json`, sau đó dùng lại tham số này để `.transform()` cho Val và Test; kiểm tra tính toàn vẹn bằng unit test (`assert_no_leak`).

---

## Bước 6. Chuẩn Hóa & Đóng Gói Tensor Cửa Sổ Trượt 3D (Scaling & Sliding Window Tensor Generator)

### Các nội dung chi tiết:
*   **Chuẩn hóa dữ liệu đóng băng (Data Scaling):**
    *   Sử dụng `MinMaxScaler` đưa giá trị về khoảng `[0, 1]` (hoặc `[-1, 1]`), bảo toàn tính không âm và tối ưu hóa cho hàm kích hoạt Sigmoid/Tanh trong mạng LSTM/RNN.
    *   Sử dụng `StandardScaler` (Z-score) khi mô hình yêu cầu dữ liệu chuẩn tắc với trung bình bằng 0, độ lệch chuẩn bằng 1.
*   **Thuật toán cắt cửa sổ trượt (Sliding Window Generator):**
    *   Chuyển đổi dữ liệu bảng 2D $(N, F)$ thành Tensor chuỗi 3D có Shape chuẩn:
        $$\mathbf{X} \in \mathbb{R}^{B \times L \times F}$$
        *   $B$ (Batch Size hoặc tổng số lượng cửa sổ mẫu).
        *   $L$ (Lookback Window / Sequence Length - số phiên nhìn lại quá khứ, ví dụ 5 ngày hoặc 60 ngày).
        *   $F$ (Features - số lượng đặc trưng đầu vào tại mỗi bước thời gian).
*   **Cấu trúc biến mục tiêu dự báo đa bước (Multi-Step Horizon):**
    *   Nhãn mục tiêu $\mathbf{Y}$ dạng vector dự báo $H$ phiên tiếp theo:
        $$\mathbf{Y}_t = [y_{t+1}, y_{t+2}, \dots, y_{t+H}] \in \mathbb{R}^{B \times H}$$
        *   $H = 1$: Dự báo 1 phiên kế tiếp.
        *   $H = 5$: Dự báo đa bước 1 tuần kế tiếp.
*   **Nghịch đảo chuẩn hóa (Inverse Scaling):**
    *   Cung cấp hàm chuyển đổi khôi phục giá trị dự báo từ không gian chuẩn hóa $[0, 1]$ về thang đo giá trị tiền tệ thực tế (USD) để tính toán các chỉ số kinh tế lượng chuẩn (RMSE, MAE, MAPE, $R^2$, Directional Accuracy).

### Phân tích 5W1H:
*   **What (Là gì?):** Bước tái cấu trúc dữ liệu bảng 2D đã chuẩn hóa thành các khối Tensor 3D $(Batch\_Size, Lookback, Features)$ và ma trận nhãn mục tiêu $(Batch\_Size, Horizon)$ để cấp dữ liệu trực tiếp cho mạng học sâu.
*   **Why (Tại sao cần làm?):** Các kiến trúc học sâu chuỗi thời gian trong PyTorch (`nn.LSTM`, `nn.GRU`, `nn.Conv1d`) đòi hỏi tensor đầu vào phải có trục thời gian độc lập để các cổng nhớ (Forget, Input, Output Gates) hoặc bộ lọc tích chập 1D thực hiện phép tính tuần tự theo đúng dòng thời gian.
*   **Where (Thực hiện ở đâu?):** Trong lớp dữ liệu PyTorch `Dataset` và `DataLoader` (module `src/datasets/`).
*   **When (Khi nào thực hiện?):** Bước kết thúc của toàn bộ pipeline dữ liệu, ngay trước khi nạp batch vào vòng lặp huấn luyện (Training Loop).
*   **Which (Sử dụng công cụ/hàm nào?):** `numpy.lib.stride_tricks.sliding_window_view`, `torch.tensor`, `torch.utils.data.Dataset`, `torch.utils.data.DataLoader`.
*   **How (Thực hiện như thế nào?):** Với mỗi chỉ số $i$, cắt lát đầu vào $X_i = data[i : i + L]$ và nhãn $Y_i = target[i + L : i + L + H]$; đóng gói thành `StockDataset`; thiết lập DataLoader (có thể shuffle trên tập Train vì mỗi mẫu đã là một cửa sổ $L$ ngày độc lập, nhưng giữ nguyên thứ tự trên tập Test để vẽ biểu đồ liền mạch); áp dụng hàm khôi phục `scaler.inverse_transform()` để đánh giá sai số trên giá USD thật.
