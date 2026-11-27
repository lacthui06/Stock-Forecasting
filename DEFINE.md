# 1. PROJECT NAME

- **Official Project Name / Short Name:** StockVision.
- **Tên mô tả:** Hệ thống Học sâu Dự đoán Giá Cổ phiếu Đa bước bằng LSTM và 1D-CNN: Thực nghiệm chuyên sâu trên Cổ phiếu Viettel Construction (`CTR.VN`).
- **Domain:** Financial Time Series Forecasting (dự báo chuỗi thời gian tài chính).
- **Project Type:** Supervised Learning / Regression (học có giám sát / hồi quy).
- **Mô tả:** Xây dựng pipeline Python chuẩn Clean Architecture nạp dữ liệu nến ngày `CTR.VN` từ Yahoo Finance (`Open`, `High`, `Low`, `Close`, `Volume`), trích xuất bộ **4 đặc trưng định lượng trực giao dừng $I(0)$ rút gọn**, huấn luyện và đối đầu trực tiếp 4 mô hình (**Linear Regression**, **ARIMA(5,1,0)**, **LSTM**, **1D-CNN**) tại 3 chân trời dự báo ($H = 1$, $H = 5$, $H = 7$) với cửa sổ nhìn lại cố định **$L = 5$ phiên (1 tuần giao dịch)**, kiểm chứng qua 3 Case Split trên 2 nhánh Git (`main`: Expanding CV, `rolling`: Fixed Rolling CV) cùng chiến lược học **TH1 (Cold Start)** và **TH2 (Warm Start)**, và triển khai giao diện tương tác web **Streamlit (`app.py`)**.

**Vai trò tài liệu:** `DEFINE.md` là nguồn chuẩn yêu cầu/phạm vi/Input–Output/acceptance criteria; `DESCRIPTION.md` là phiếu đăng ký tóm tắt; `walkthrough.md` là tài liệu sống duy nhất ghi phương pháp, nhật ký thực nghiệm và kết quả định lượng thực tế; `DESIGN.md` mô tả kiến trúc kỹ thuật.

---

# 2. PROBLEM

## 2.1. Current Situation (Hiện trạng)
Giá cổ phiếu thay đổi theo từng phiên giao dịch dưới ảnh hưởng của dòng tiền, biến động thanh khoản và cấu trúc vi mô thị trường. Cổ phiếu **CTR.VN** (Tổng Công ty Cổ phần Công trình Viettel - Sàn HOSE, biên độ trần/sàn $\pm 7\%$) trải qua các pha chuyển dịch xu hướng (regime shift) rõ nét giữa giai đoạn tăng trưởng mạnh 2022–2024 và pha điều chỉnh 2025–2026. Bài toán đặt ra là sử dụng dữ liệu lịch sử đã có sau khi phiên $t$ đóng cửa để dự báo chính xác giá đóng cửa (`Close`, đơn vị VND) tại phiên $t+1$ ($H=1$), chuỗi 5 phiên kế tiếp ($H=5$, 1 tuần giao dịch) và chuỗi 7 phiên kế tiếp ($H=7$) từ cửa sổ ngắn hạn cố định $L = 5$ phiên.

## 2.2. Pain Points (Điểm đau)
| Nhóm | Vấn đề |
|---|---|
| Người dùng / Nhà phân tích | Khó đối chiếu định lượng công bằng giữa mô hình thống kê cổ điển và học sâu trên cùng tập lịch sử, khó thử nghiệm trực quan theo thời gian thực |
| Người phát triển | Dễ chia tập sai trục thời gian, fit scaler trên tương lai (data leakage), giữ quá nhiều đặc trưng đa cộng tuyến làm nhiễu mạng nơ-ron trên chuỗi tài chính ngắn |
| Hạn chế bài toán | Chuỗi giá thô mang tính không dừng $I(1)$ khiến mạng học sâu dễ bão hòa khi thị trường dịch chuyển ngoài miền phân phối train |

## 2.3. Impact (Tác động)
Sản phẩm cung cấp pipeline module hóa trong `src/`, 4 Jupyter Notebooks chuyên biệt, bộ báo cáo kỹ thuật HTML và **ứng dụng web Streamlit (`app.py`)** nạp trực tiếp trọng số thực tế để kiểm định Backtest trên Holdout Test và dự báo Live 1/5/7 phiên tiếp theo. Giá trị nghiên cứu nằm ở việc đánh giá khách quan sự đánh đổi giữa mô hình thống kê và Deep Learning dưới các cơ chế Walk-Forward CV và TH1 Cold / TH2 Warm Start.

---

# 3. TARGET USER

| Attribute | Description | Requirement |
|---|---|---|
| User Group | Nhà đầu tư cá nhân, chuyên viên phân tích kỹ thuật và định lượng (Quant Analyst) | Xem dự báo, bảng metrics, biểu đồ chẩn đoán và chạy mô phỏng tương tác trên `CTR.VN` |
| Goals | Dự báo giá đóng cửa `CTR.VN` ở chân trời $H \in \{1, 5, 7\}$ từ $L=5$ phiên gần nhất | Chọn mô hình, chân trời, chiến lược CV; xem Backtest và Live Forecast theo đơn vị VND |
| Interface | Ứng dụng Web Streamlit (`app.py`) + 4 Notebooks (`notebooks/`) + Báo cáo HTML (`report/`) | Giao diện 100% Tiếng Việt có dấu, 0 emoji, đọc checkpoint thật từ đĩa |

---

# 4. INPUT / OUTPUT

## 4.1. Input Specification

### A. Data Source
- **Nguồn**: Yahoo Finance qua `yfinance` (`auto_adjust=False`, `interval=1d`), snapshot cache bất biến tại `data/raw/CTR.VN.csv`.
- **Mã cổ phiếu duy nhất**: `CTR.VN` (Tổng Công ty CP Công trình Viettel - Sàn HOSE, Việt Nam, đơn vị VND, biên độ trần/sàn $\pm 7\%$).
- **Quy mô snapshot hiện hành**: 1,238 phiên giao dịch hợp lệ từ `2022-02-23` đến `2026-11-20`.

### B. Raw Data, Bộ 4 Đặc trưng Rút gọn & Cơ sở chọn $L = 5$
1. **Dữ liệu thô 5 cột OHLCV**: `Date`, `Open`, `High`, `Low`, `Close` (mục tiêu duy nhất, đơn vị VND), `Volume` (+ `Dividends`, `Stock Splits`).
2. **Bộ 4 Đặc trưng Trực giao Dừng $I(0)$ Rút gọn (`src/datasets/features.py`)**:
   Sau kiểm toán đa cộng tuyến từ EDA và kỹ thuật đặc trưng, dự án loại bỏ các đặc trưng dư thừa có tương quan cao (`intraday_body` có $r \approx 0.83$ với `log_return`; `rsi_14_norm` có $r \approx 0.86$ với `trend_dist_ma20`; và `upper_shadow`) để giữ lại **đúng 4 đặc trưng cốt lõi độc lập thông tin**:
   1. `log_return`: $f_1 = \ln(\text{Close}_t / \text{Close}_{t-1})$ — tỷ suất sinh lời dừng $I(0)$.
   2. `intraday_spread`: $f_2 = (\text{High}_t - \text{Low}_t) / \text{Close}_t$ — biên độ dao động rủi ro trong phiên.
   3. `volume_ratio`: $f_3 = \ln(\text{Volume}_t / \text{MA}_{20}(\text{Volume}_t))$ — đột biến thanh khoản log chuẩn hóa quanh $0$.
   4. `trend_dist_ma20`: $f_4 = (\text{Close}_t - \text{MA}_{20}(\text{Close}_t)) / \text{MA}_{20}(\text{Close}_t)$ — khoảng cách lệch chuẩn so với xu hướng trung hạn 20 phiên.
3. **Cơ sở chọn Lookback Window $L = 5$ (cố định)**:
   - Theo phân rã chuỗi mùa vụ tài chính (period = 5 phiên/tuần) và đồ thị PACF, hàm tự tương quan riêng phần cắt cụt ngay sau Lag 1–2.
   - Cửa sổ $L = 5$ ngày giao dịch (trọn vẹn 1 tuần giao dịch Thứ 2 $\to$ Thứ 6) giúp nắm bắt xung lượng ngắn hạn mới nhất và tránh nạp nhiễu quá khứ đã được thị trường chiết khấu, giảm overfitting cho cả LSTM và 1D-CNN.
4. **Biến đổi mục tiêu chống Out-of-Distribution Shift & Thiết kế `input_dim=1` cho Deep Learning**:
   - Bộ 4 đặc trưng $I(0)$ trên dùng cho bước EDA, kiểm định đa cộng tuyến (Heatmap chung 9×9 với OHLCV) và làm nhánh đối chứng đa biến (`4F`, `input_dim=4`).
   - Thực nghiệm đối chứng 3 Case Đầu vào (`scripts/run_input_ablation.py` trên Holdout Test) gồm **`1F: log_return` (`input_dim=1`)**, **`4F: 4 Đặc trưng I(0)` (`input_dim=4`)** và **`1F: Close gốc C` (`MinMaxScaler`)** xác nhận `1F log_return` ổn định và cao nhất ở đa bước (`LSTM H=5 R²=0.757`, `H=7 R²=0.662`). Do đó pipeline chính thức dùng chuỗi $4$ bước `log_return` từ $L=5$ giá đóng cửa với tensor **`(Batch, 4, 1)` (`input_dim=1`)**, dự báo $\hat{r}_{t+h}$, rồi khôi phục giá VND theo công thức nhân quả: $\hat{P}_{t+h} = P_t \cdot \exp(\hat{r}_{t+h})$.

### C. Input Configuration (`config/default_config.yaml`)
| Tham số | Kiểu / Đơn vị | Giá trị Confirmed |
|---|---|---|
| `ticker` | string | `CTR.VN` (mã duy nhất) |
| `period` / `interval` | string | `5y` / `1d`, `auto_adjust: false` |
| `target_col` | string | `Close` (VND) |
| `lookback` | int (phiên) | `5` (cố định 1 tuần giao dịch) |
| `horizons` | int (phiên) | `1` (Notebook 03), `5` & `7` (Notebook 04) |
| `features_eda` | danh sách 4 biến dừng | `log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20` |
| `dl_input_dim` | int | `1` (chuỗi `log_return` đơn biến shape `(B, 4, 1)` từ $L=5$ `Close`) |
| `split` | tuple | `0.70 / 0.15 / 0.15` (Train 866 / Val 185 / Test 187) |
| `training` | hyperparameters | `epochs=20`, `lr=0.005`, `Adam`, `HuberLoss`, `seed=42` (`warm_epochs=12`, `warm_lr=0.002`) |
| `models` | 4 lớp mô hình | `Linear Regression`, `ARIMA(5,1,0)`, `LSTM(32,2,0.1)`, `1D-CNN(32,3,0.1)` |

### D. Validation và Anti-Leakage Rules
- Phân chia chuỗi theo đúng trình tự thời gian, tuyệt đối không shuffle chuỗi gốc.
- Không nội suy giá bằng dữ liệu tương lai; ngày nghỉ sàn HOSE giữ nguyên trục phiên thực tế.
- `MinMaxScaler`, tham số chuẩn hóa OLS/DL và ước lượng ARIMA chỉ được fit trên tập Train tương ứng của mỗi split/fold.

## 4.2. Data Processing & Cross-Validation Architecture
Hệ thống thực nghiệm đồng bộ 3 Case Split across 2 Git branches:
1. **Case Split 1 (Single-Split Chronological 70/15/15)**: Train `0..866`, Val `866..1051`, Holdout Test `1051..1238` (áp dụng cho cả `H=1` và `H=5, 7`).
2. **Case Split 2 (Expanding Window Walk-Forward CV — Branch `main`)**: Development set `n_dev = 1051` chia 3 Fold mở rộng lũy tiến (`0->600` val `600:750`, `0->750` val `750:900`, `0->900` val `900:1051`) và Holdout Test `0->1051` đánh giá trên `[1051:1238]`.
3. **Case Split 3 (Fixed Rolling Window Walk-Forward CV — Branch `rolling`)**: Cửa sổ Train trượt cố định 600 phiên (`0->600` val `600:750`, `150->750` val `750:900`, `300->900` val `900:1051`, Holdout Test `451->1051` đánh giá trên `[1051:1238]`).
4. **2 Chiến lược học**: `TH1: Cold Start` (khởi tạo lại trọng số từ đầu cho cả 4 mô hình) và `TH2: Warm Start` (kế thừa state dictionary qua từng Fold cho LSTM & 1D-CNN; Linear Regression & ARIMA gắn `N/A (OLS/Stat)`).

## 4.3. Output & UI Specification
- **Outputs CSV & Checkpoints**: Lưu đầy đủ trong `outputs/published/` và `outputs/published/models/` (gồm checkpoint `.pt` thực tế + `registry.json` cho `Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN` ở $H \in \{1, 5, 7\}$).
- **4 Notebooks chuyên biệt**: `01_eda.ipynb`, `02_feature_engineering.ipynb`, `03_modeling.ipynb` ($H=1$), `04_multi_step_extension.ipynb` ($H=5, 7$).
- **Thực nghiệm Bổ sung & Chẩn đoán (Extensions)**:
  - **Đối chứng 3 Case Đầu vào**: `1F log_return` vs `4F I(0)` vs `1F Close gốc C` (`input_ablation_results.csv`, `ctr_input_ablation_comparison.png`).
  - **So sánh Direct vs. Recursive ("4 cũ + 1 mới")**: Đối chiếu chiến lược đa bước trực tiếp ($H=5, 7$) với đệ quy dùng mô hình $H=1$ (`multistep_direct_vs_recursive.csv`).
  - **CPU Resource Benchmark**: Đo thời gian huấn luyện, độ trễ suy luận (ms/sample), dung lượng model và bộ nhớ RAM trên CPU (`model_benchmark_resources.csv`).
  - **Learning Curves & Heatmaps Đa bước `H=5, 7`**: Theo dõi Huber Loss qua 20 epochs (`learning_curves_history.csv`), Performance Heatmap $R^2$ theo Fold & `TH1/TH2` cho đủ $H \in \{1, 5, 7\}$ (`h1/h5/h7_cv_heatmap_summary.png`) và Kiểm chứng Siêu tham số trên Validation `866..1051` (`ctr_val_hyperparam_audit.png`).
- **Ứng dụng Web Streamlit (`app.py`)**:
  - Tab 1: **Live Forecast & Biểu đồ Nến Nhật ($L=5 \to H \in \{1,5,7\}$)** — nạp 5 phiên mới nhất từ `data/raw/CTR.VN.csv`, tùy chọn cập nhật dữ liệu mới từ `yfinance`, hiển thị Candlestick + MA20/MA50 + Rangeslider, hoặc chỉnh sửa 5 mức giá đóng cửa đầu vào để suy luận thời gian thực từ checkpoint thật.
  - Tab 2: **Backtest trên Holdout Test** — chọn mô hình, chân trời ($H=1,5,7$), chiến lược/nhánh CV, kéo chọn origin kiểm thử để xem trực tiếp cửa sổ lookback $L=5$ ngày + đường giá Actual vs Predicted và chỉ số sai số VND.
  - Tab 3: **Benchmark, Learning Curves & Phân Tích Dữ Liệu** — bảng metric định lượng, so sánh Expanding vs Rolling CV, Direct vs Recursive, CPU Resource Benchmark, Learning Curves và biểu đồ EDA xuất bản.
- **Báo cáo HTML & Slide Thuyết trình (`report/`)**: Báo cáo kỹ thuật tương tác (`report/index.html`, `report/walkthrough.html` ưu tiên biểu đồ trước & thu gọn bảng chi tiết) và bộ Slide 5 phút (`report/presentation_5min.html`, `report/presentation_5min.pdf`).

---

# 5. CORE FEATURES & 4 CORE MODELS

1. **Linear Regression**: Hồi quy tuyến tính chuẩn hóa mean-std cục bộ cửa sổ $L=5$ dự báo đa đầu ra $H \in \{1, 5, 7\}$.
2. **ARIMA(5,1,0)**: Mô hình kinh tế lượng tự hồi quy vi phân bậc 1 (`d=1`, `p=5`, `q=0`) fit trên tập Train và trượt quan sát thực với `refit=False`.
3. **LSTM (`LSTMForecaster`)**: Mạng hồi quy 2 tầng (`hidden_dim=32, num_layers=2, dropout=0.1`) học trên chuỗi Log Return của $L=5$ phiên.
4. **1D-CNN (`CNN1DForecaster`)**: Mạng tích chập 1 chiều (`channels=32, kernel_size=3, dropout=0.1`, `min_lookback=2`) quét mẫu hình nến $L=5$ phiên trên không gian Log Return.

*(Dự án KHÔNG sử dụng các mô hình thử nghiệm cũ như BiLSTM, Attention-BiLSTM, ARIMAX, Stacking Ensemble, Ridge hay Chronos trong pipeline hiện hành.)*

---

# 6. EVALUATION CRITERIA

- **Chỉ số đo lường**: RMSE (VND), MAE (VND), MAPE (%), $R^2$ Score, Directional Accuracy — DA (%).
- **Nguyên tắc liêm chính số liệu (Numerical Honesty)**: Mọi con số công bố trong `walkthrough.md`, `README.md`, 4 notebooks, Streamlit và HTML phải trích xuất 100% từ kết quả thực thi trên `CTR.VN` ($L=5$). Không tự sửa ngưỡng hay ngụy tạo chỉ số khi một mô hình không vượt được baseline.
- **Kiểm thử phần mềm**: Bộ unit/integration test `pytest` vượt qua toàn bộ ca kiểm thử trước khi đóng gói bàn giao.
