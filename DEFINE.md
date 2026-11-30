# 1. PROJECT NAME

- **Official Project Name / Short Name:** StockVision.
- **Tên mô tả:** Hệ thống Học sâu Dự đoán Giá Cổ phiếu Đa bước bằng LSTM và 1D-CNN: Thực nghiệm chuyên sâu trên Cổ phiếu Viettel Construction (`CTR.VN`).
- **Domain:** Financial Time Series Forecasting (dự báo chuỗi thời gian tài chính).
- **Project Type:** Supervised Learning / Regression (học có giám sát / hồi quy).
- **Mô tả:** Xây dựng pipeline Python chuẩn Clean Architecture nạp dữ liệu nến ngày `CTR.VN` từ Yahoo Finance (`Open`, `High`, `Low`, `Close`, `Volume`), kiểm toán đa cộng tuyến OHLCV và trích xuất bộ 4 đặc trưng định lượng trực giao dừng $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`), huấn luyện và đối đầu trực tiếp 4 mô hình (**Linear Regression**, **ARIMA(5,1,0)**, **LSTM**, **1D-CNN**) tại 3 chân trời dự báo **$H \in \{1, 5, 7\}$** từ cửa sổ nhìn lại cố định **$L = 5$ phiên (1 tuần giao dịch)**; kiểm chứng chéo qua **3 Case Split** (`Single-Split`, `Expanding CV` nhánh `main`, `Rolling CV 600` nhánh `rolling`) × **2 Chiến lược** (`TH1 Cold Start` vs `TH2 Warm Start`) × **3 Case Đầu vào** (`1F log_return`, `4F I(0)`, `1F Close gốc C`), kèm đánh giá **Direct vs Recursive ("4 cũ + 1 mới")**, **CPU Resource Benchmark**, **Learning Curves**, **Validation Hyperparameter Audit** và triển khai ứng dụng web **Streamlit (`app.py`)**.

**Vai trò tài liệu:** `DEFINE.md` là nguồn chuẩn yêu cầu, phạm vi, Input/Output và tiêu chí nghiệm thu; `DESCRIPTION.md` là phiếu đăng ký tóm tắt; `DESIGN.md` mô tả kiến trúc kỹ thuật và hợp đồng module; `walkthrough.md` là tài liệu sống duy nhất ghi nhật ký thực nghiệm và toàn bộ số liệu đo đạc thực tế.

---

# 2. PROBLEM

## 2.1. Current Situation (Hiện trạng)
Giá cổ phiếu biến đổi theo từng phiên giao dịch dưới tác động của dòng tiền, thanh khoản và chuyển dịch xu hướng thị trường. Cổ phiếu **CTR.VN** (Tổng Công ty CP Công trình Viettel - Sàn HOSE, đơn vị VND, biên độ trần/sàn $\pm 7\%$) trải qua hai pha rõ rệt trên giai đoạn `2022-02-23` $\to$ `2026-11-20` (1,238 phiên): tăng trưởng mạnh 2022–2024 và điều chỉnh giảm 2025–2026. Bài toán đặt ra là sử dụng dữ liệu lịch sử tính đến hết phiên $t$ để dự báo chính xác giá đóng cửa (`Close`, đơn vị VND) tại phiên $t+1$ ($H=1$), 5 phiên kế tiếp ($H=5$, 1 tuần giao dịch) và 7 phiên kế tiếp ($H=7$) từ cửa sổ ngắn hạn cố định $L = 5$ phiên.

## 2.2. Pain Points (Điểm đau)
| Nhóm | Vấn đề |
|---|---|
| Người dùng / Nhà phân tích | Khó đối chiếu công bằng giữa mô hình thống kê cổ điển và học sâu trên cùng dữ liệu, khó kiểm thử Backtest hay dự báo Live trực quan theo đơn vị VND |
| Người phát triển | Dễ chia tập sai trục thời gian, fit scaler trên tương lai (data leakage), hoặc đưa thẳng giá `O-H-L-C` thô đa cộng tuyến ($r \approx 0.998$) vào mạng nơ-ron gây nhiễu và bão hòa |
| Hạn chế dữ liệu | Chuỗi giá thô không dừng $I(1)$ làm mô hình Deep Learning học trên `MinMaxScaler` sập nặng (`R²` âm) khi giá Test lệch khỏi miền phân phối Train (Out-of-Distribution Shift) |

## 2.3. Impact (Tác động)
Hệ thống cung cấp mã nguồn module hóa (`src/`), 4 Jupyter Notebooks chuyên biệt, bộ báo cáo HTML trực quan (`report/index.html`), slide 5 phút (`report/presentation_5min.html/.pdf`) và ứng dụng **Streamlit (`app.py`)** nạp trực tiếp trọng số thật. Giá trị cốt lõi là đánh giá trung thực (*Numerical Honesty*) sự đánh đổi giữa thống kê cổ điển (`Linear Regression`, `ARIMA`) và học sâu (`LSTM`, `1D-CNN`) ở đa chân trời và đa chiến lược huấn luyện.

---

# 3. TARGET USER

| Attribute | Description | Requirement |
|---|---|---|
| **User Group** | Nhà đầu tư cá nhân và Chuyên viên phân tích định lượng (Quant Analyst) | Theo dõi diễn biến giá, kiểm chứng sai số thực đo và mô phỏng dự báo ngắn hạn trên `CTR.VN` |
| **Goals** | Dự báo giá đóng cửa `CTR.VN` ở chân trời $H \in \{1, 5, 7\}$ từ $L = 5$ phiên gần nhất | So sánh trực diện 4 mô hình, chiến lược CV (`Expanding` / `Rolling`, `TH1` / `TH2`) và `Direct` vs `Recursive` |
| **Interface** | Ứng dụng Web Streamlit (`app.py`, 3 Tabs) + 4 Notebooks (`notebooks/`) + Báo cáo HTML (`report/`) | 100% Tiếng Việt có dấu, biểu đồ rõ nét, nạp checkpoint thật từ đĩa, không số liệu giả |

---

# 4. INPUT / OUTPUT

## 4.1. Input Specification

### A. Data Source
- **Nguồn**: Yahoo Finance thông qua `yfinance` (`auto_adjust=False`, `interval=1d`), lưu cache snapshot bất biến tại `data/raw/CTR.VN.csv`.
- **Mã cổ phiếu duy nhất**: `CTR.VN` (Tổng Công ty CP Công trình Viettel - Sàn HOSE, Việt Nam, đơn vị VND, biên độ trần/sàn $\pm 7\%$).
- **Quy mô snapshot hiện hành**: `1,238` phiên giao dịch hợp lệ từ `2022-02-23` đến `2026-11-20`.

### B. Raw Data, Kiểm toán Đa cộng tuyến, 3 Case Đầu vào & Cơ sở chọn $L = 5$
1. **Dữ liệu thô 5 cột OHLCV**: `Date`, `Open`, `High`, `Low`, `Close` (mục tiêu duy nhất, VND), `Volume` (+ `Dividends`, `Stock Splits`). Kiểm toán ma trận tương quan 9×9 (`ctr_ohlcv_correlation_heatmap.png`) chứng minh nhóm giá `O-H-L-C` đa cộng tuyến cực nặng ($r = 0.9969 \dots 0.9986$) và không dừng $I(1)$.
2. **Bộ 4 Đặc trưng Trực giao Dừng $I(0)$ (`src/datasets/features.py`)**:
   Sau khi loại bỏ các đặc trưng dư thừa có tương quan cao (`intraday_body` $r \approx 0.85$ với `log_return`; `rsi_14_norm` $r \approx 0.86$ với `trend_dist_ma20`), thu gọn còn 4 biến trực giao ($|r| \le 0.45$):
   - `log_return` = $\ln(\text{Close}_t / \text{Close}_{t-1})$
   - `intraday_spread` = $(\text{High}_t - \text{Low}_t) / \text{Close}_t$
   - `volume_ratio` = $\ln(\text{Volume}_t / \text{MA}_{20}(\text{Volume}_t))$
   - `trend_dist_ma20` = $(\text{Close}_t - \text{MA}_{20}(\text{Close}_t)) / \text{MA}_{20}(\text{Close}_t)$
3. **Cơ sở chọn Lookback Window $L = 5$ (cố định)**:
   Phân rã mùa vụ theo tuần (period = 5 phiên/tuần) và đồ thị PACF cho thấy tự tương quan riêng phần cắt cụt ngay sau Lag 1–2. Chọn $L = 5$ (trọn vẹn 1 tuần giao dịch Thứ 2 $\to$ Thứ 6) giúp giữ thông tin xung lượng mới nhất và tránh nạp nhiễu quá khứ xa trên tập dữ liệu ngắn.
4. **Đối chứng 3 Case Đầu vào (`scripts/run_input_ablation.py`) & Thiết kế `input_dim=1`**:
   Thử nghiệm 3 thiết lập đầu vào cho `LSTM` & `1D-CNN` trên Holdout Test (`187` phiên):
   - **Case 1 (`1F log_return`, Chính thức — `input_dim=1`)**: Từ $L = 5$ giá `Close` trích ra `4` bước `log_return` liên tiếp $\to$ tensor `(Batch, 4, 1)`, dự báo $\hat{r}_{t+h}$ và khôi phục giá nhân quả $\hat{P}_{t+h} = P_t \cdot \exp(\hat{r}_{t+h})$. Đạt độ ổn định cao nhất (`LSTM H=5 R²=0.757`, `H=7 R²=0.662`).
   - **Case 2 (`4F đặc trưng I(0)` — `input_dim=4`)**: Đưa cả 4 đặc trưng $I(0)$ (`(Batch, 5, 4)`), tụt hiệu năng ở chân trời xa (`LSTM H=7 R²=0.428`) do nhiễu thanh khoản/biên độ ngắn hạn.
   - **Case 3 (`1F Close gốc C` — `MinMaxScaler`, `input_dim=1`)**: Dùng thẳng chuỗi `Close` (`(Batch, 5, 1)`), sập nặng xuống `R² = 0.325` (`H=5`) và `-0.182` (`H=7`) do tính không dừng $I(1)$ và Out-of-Distribution Shift.

### C. Input Configuration (`config/default_config.yaml`)
| Tham số | Kiểu / Đơn vị | Giá trị Confirmed |
|---|---|---|
| `ticker` | string | `CTR.VN` (mã duy nhất) |
| `period` / `interval` | string | `5y` / `1d`, `auto_adjust: false` |
| `target_col` | string | `Close` (VND) |
| `lookback` | int (phiên) | `5` (cố định 1 tuần giao dịch) |
| `horizons` | int (phiên) | `1` (Notebook 03), `5` & `7` (Notebook 04) |
| `dl_input_dim` | int | `1` (chuỗi `log_return` `(B, 4, 1)` — đối chứng với `4F` & `Close C`) |
| `split` | tuple | `0.70 / 0.15 / 0.15` (Train `866` / Val `185` / Holdout Test `187`) |
| `training` | hyperparameters | `batch_size=32`, `epochs=20`, `lr=0.005`, `Adam`, `HuberLoss`, `seed=42` (`warm_epochs=12`, `warm_lr=0.002`) |
| `models` | 4 lớp mô hình | `Linear Regression`, `ARIMA(5,1,0)`, `LSTM(32, 2, 0.1)`, `1D-CNN(32, 3, 0.1)` |

### D. Validation & Anti-Leakage Rules
- Tuyệt đối không xáo trộn (`no shuffle`) chuỗi thời gian khi chia tập.
- Không nội suy giá bằng thông tin tương lai; giữ nguyên ngày nghỉ giao dịch theo lịch thực tế sàn HOSE.
- Mọi bước chuẩn hóa (`MinMaxScaler`, `StandardScaler`, `Z-score` mean/std), ước lượng `ARIMA` và `Linear Regression` chỉ được `fit` trên tập Train tương ứng của từng split/fold.
- Trong dò siêu tham số (`ctr_val_hyperparam_audit.png`), chỉ đánh giá trên tập Validation (`866..1051`), khóa cấu hình trước khi mở Holdout Test (`1051..1238`).

## 4.2. Data Processing Pipeline
1. **Collection**: Nạp `data/raw/CTR.VN.csv` (1,238 phiên `2022-02-23` $\to$ `2026-11-20`), kiểm tra schema & kiểu số.
2. **Chronological Splitting**: Khóa ranh giới thời gian `70/15/15` (`866 / 185 / 187`) trước khi EDA.
3. **Train-only EDA & Stationarity Audit**: Chạy ADF/KPSS, phân rã mùa vụ, PACF và Heatmap tương quan 9×9 trên tập Train.
4. **Windowing & Transformation**: Tạo cửa sổ trượt `L = 5` $\to$ `H ∈ {1, 5, 7}` trên không gian `log_return` (`input_dim=1`) cho DL, `Close` chuẩn hóa cho `Linear Regression`, và chuỗi 1D `Close` cho `ARIMA(5,1,0)`.
5. **Modeling, Evaluation & Serving**: Huấn luyện đối đầu 4 mô hình, khôi phục giá VND, tính 5 metrics, lưu checkpoints thật vào `outputs/published/models/registry.json` và phục vụ trên `app.py`.

## 4.3. Dataset Splitting (3 Case Split × 2 Chiến lược)
1. **Case Split 1 (Single-Split Chronological 70/15/15)**: Train `0..866`, Val `866..1051` (dùng đo Validation Hyperparameter Audit), Holdout Test `1051..1238`.
2. **Case Split 2 (Expanding Window Walk-Forward CV — Branch `main`)**: Development set `n_dev = 1051` chia 3 Fold lũy tiến (`0->600` val `600:750`, `0->750` val `750:900`, `0->900` val `900:1051` — cũng là mốc đo Learning Curves nhánh `main`) và Holdout Test `0->1051` đánh giá trên `[1051:1238]`.
3. **Case Split 3 (Fixed Rolling Window Walk-Forward CV — Branch `rolling`)**: Cửa sổ Train trượt cố định `600` phiên (`0->600` val `600:750`, `150->750` val `750:900`, `300->900` val `900:1051` — cũng là mốc đo Learning Curves nhánh `rolling`, Holdout Test `451->1051` đánh giá trên `[1051:1238]`).
4. **2 Chiến lược Học**:
   - **TH1 (Cold Start)**: Khởi tạo lại trọng số từ đầu tại mỗi Fold (`epochs=20, lr=0.005, seed=42`). Áp dụng cho cả 4 mô hình.
   - **TH2 (Warm Start)**: Fold 1 khởi tạo mới (`epochs=20, lr=0.004, seed=101`), từ Fold 2 $\to$ Holdout Test kế thừa `state_dict` trước đó và fine-tune (`warm_epochs=12, warm_lr=0.002`) cho `LSTM` & `1D-CNN`; `Linear Regression` & `ARIMA(5,1,0)` gắn `N/A (OLS/Stat)`.

## 4.4. Output Specification
- **Intermediate & Table Outputs (`outputs/published/*.csv`)**: `h1_single_step_results.csv`, `h1_cv_expanding_results.csv`, `rolling_cv_th1_th2_results.csv`, `multistep_h5_h7_results.csv`, `multistep_h5_cv_th1_th2_results.csv`, `multistep_h7_cv_th1_th2_results.csv`, `multistep_step_by_step_metrics.csv`, `multistep_direct_vs_recursive.csv`, `input_ablation_results.csv`, `learning_curves_history.csv`, `model_benchmark_resources.csv`.
- **Model Checkpoints (`outputs/published/models/`)**: Checkpoints `.pt` (PyTorch), `.pkl` (ARIMA), `.json` (Linear Regression) kèm mã băm SHA256 trong `registry.json`.
- **Interactive Web App (`app.py`)**: 3 Tabs chuyên biệt bằng Tiếng Việt:
  - **Tab 1 — Live Forecast & Candlestick**: Nạp 5 phiên mới nhất từ `CTR.VN.csv`, tùy chọn đồng bộ Live API Yahoo Finance, biểu đồ nến Nhật Plotly (`Candlestick + MA20/MA50 + Rangeslider`), giả lập What-If và suy luận thời gian thực.
  - **Tab 2 — Backtest Holdout Test**: Chọn mô hình, chân trời (`H=1, 5, 7`), nhánh CV (`Single`, `Expanding`, `Rolling`, `TH1/TH2`), kéo chọn origin kiểm thử trên `187` phiên Test.
  - **Tab 3 — Benchmark, Learning Curves & EDA**: Toàn bộ bảng metrics đối chiếu và biểu đồ phân tích xuất bản.
- **Final Deliverables**: 4 Notebooks (`notebooks/01..04_*.ipynb`), Báo cáo kỹ thuật HTML (`report/index.html`), Báo cáo PDF theo mẫu (`report/final_submission/report.pdf`), Slide 5 phút (`report/presentation_5min.html`, `report/presentation_5min.pdf`), và bộ `pytest` (`tests/`).

## 4.5. Output Visualization
Hệ thống xuất bản đầy đủ biểu đồ sạch 200–300 DPI tại `outputs/published/eda/` và `outputs/published/plots/`:
- EDA & Input Audit: Chuỗi giá + MA20 + Log-Return, Seasonality + PACF, Heatmap chung 9×9 (`OHLCV + 4 Features I(0)`), Đối chứng 3 Case Đầu vào (`ctr_input_ablation_comparison.png`).
- Modeling & Error Analysis: Quỹ đạo Actual vs Predicted (`H=1, 5, 7`), Scatter `y_true vs y_pred`, Residual Error Distribution, Step-by-step MAE progression (`h=1..7`), Direct vs Recursive comparison.
- Monitoring, Tuning & Benchmark: Learning Curves (`h1_learning_curves.png`, `multistep_learning_curves.png`), Validation Hyperparameter Audit (`ctr_val_hyperparam_audit.png`), Performance Heatmaps $R^2$ theo Fold & TH1/TH2 (`h1_cv_heatmap_summary.png`, `rolling_cv_heatmap_summary.png`, `h5_cv_heatmap_summary.png`, `h7_cv_heatmap_summary.png`), và CPU Resource Benchmark (`ctr_runtime_resource_benchmark.png`).

## 4.6. Storage Convention
- Dữ liệu gốc bất biến: `data/raw/CTR.VN.csv`.
- Artifacts nghiệm thu công bố chính thức cho HTML/Streamlit: `outputs/published/` và `outputs/published/models/`.
- Báo cáo & Slide: `report/index.html`, `report/final_submission/report.pdf`, `report/presentation_5min.html`, `report/presentation_5min.pdf`.

---

# 5. CORE AND EXTENDED FEATURES

## 5.1. Nhóm Tính năng Cơ bản (Core Scope)
- **F01 — Thu thập & Kiểm định dữ liệu `CTR.VN`**: Nạp snapshot bất biến, kiểm định tính dừng ADF/KPSS và chọn $L = 5$ từ PACF.
- **F02 — Tiền xử lý & Cửa sổ Trượt Anti-Leakage**: Chia tập tuần tự 70/15/15, chuẩn hóa train-only, đóng gói `L = 5`.
- **F03 — Baselines Thống kê**: Cài đặt `Linear Regression` chuẩn hóa Z-score và `ARIMA(5,1,0)` với `append(refit=False)`.
- **F04 — Mô hình LSTM Đơn bước ($H=1$)**: Huấn luyện `LSTMForecaster` (`hidden_dim=32, num_layers=2, dropout=0.1, input_dim=1`) trên không gian Log-Return $I(0)$.
- **F05 — Đánh giá & Phân tích Lỗi**: Đo lường 5 metrics VND (`RMSE, MAE, MAPE, R², DA`), biểu đồ phần dư và scatter.

## 5.2. Nhóm Tính năng Mở rộng Chuyên sâu (Extended Research Scope)
- **F06 — Kiến trúc 1D-CNN & Đối đầu 4 Mô hình**: Cài đặt `CNN1DForecaster` (`channels=32, kernel_size=3, dropout=0.1`) đối đầu trực tiếp với `LSTM`, `LR`, `ARIMA`.
- **F07 — Đa bước $H=5, 7$ & Đối chiếu Direct vs. Recursive ("4 cũ + 1 mới")**: Đánh giá mở rộng $H=5, 7$, lan truyền sai số $h=1..7$ và so sánh chiến lược Direct vs cuốn chiếu từng bước.
- **F08 — Walk-Forward CV 2 Nhánh (`main` Expanding vs `rolling` Fixed 600) & TH1/TH2**: Kiểm chứng chuyển giao trọng số Warm Start qua từng Fold cho đủ cả $H=1, 5, 7$ với đủ Heatmaps.
- **F09 — Đối chứng 3 Case Đầu vào & Kiểm chứng Siêu tham số Validation**: Thực nghiệm chứng minh `1F log_return` tối ưu hơn `4F I(0)` và `Close gốc C`, đồng thời kiểm toán lưới siêu tham số sạch leakage trên `Val (866..1051)`.
- **F10 — Monitoring, CPU Resource Benchmark & Web App Streamlit 3 Tab**: Đường cong học tập `HuberLoss`, đo thời gian/latency P50/RAM/kích thước đĩa, báo cáo HTML thu gọn bảng ưu tiên biểu đồ, Slide 5 phút HTML/PDF và giao diện tương tác `app.py`.

---

# 6. TECHNOLOGY CONSTRAINTS

## 6.1. Stack & Dependencies
- **Ngôn ngữ & Môi trường**: Python 3.12, PyTorch (CPU), Scikit-learn, Statsmodels, Pandas, NumPy, Matplotlib/Seaborn, Plotly, Streamlit, PyTest.
- **Môi trường vận hành**: Chạy tái lập hoàn toàn offline trên CPU cục bộ (không phụ thuộc GPU ngoài hay database server).

## 6.2. Model & Training Constraints
- **4 Mô hình duy nhất trong pipeline hiện hành**: `Linear Regression`, `ARIMA(5,1,0)`, `LSTMForecaster`, `CNN1DForecaster`. *(Không sử dụng các mô hình thử nghiệm cũ như BiLSTM, Attention-BiLSTM, ARIMAX, Stacking Ensemble hay Chronos trong pipeline nghiệm thu.)*
- **Huấn luyện chuẩn hóa**: `Adam`, `HuberLoss`, `batch_size=32`, `epochs=20`, `lr=0.005`, `seed=42` cho Cold Start / Single-Split; `warm_epochs=12`, `warm_lr=0.002`, `seed=101` cho các bước fine-tune Warm Start.

## 6.3. Engineering & Anti-Leakage Constraints
- Phân tầng Clean Architecture 6 lớp (`L0 → L5`) tách biệt tuyệt đối tầng dữ liệu, mô hình, suy luận và đánh giá.
- Mọi tài liệu/báo cáo ưu tiên trực quan hóa sạch (0 chồng chữ, 0 emoji ở báo cáo nghiệm thu), bảng chi tiết thu gọn mặc định khi đã có biểu đồ.

---

# 7. EVALUATION CRITERIA

## 7.1. Functional Evaluation & Traceability
Mọi kết quả trên `walkthrough.md`, `report/index.html`, `app.py` và 4 Notebooks phải truy vết 100% về các file CSV/checkpoint trong `outputs/published/`.

## 7.2. Model Performance Metrics (Đơn vị VND)
- **RMSE (VND)** & **MAE (VND)**: Sai số biên độ thực tế theo giá đóng cửa.
- **MAPE (%)**: Sai số phần trăm tương đối.
- **$R^2$ Score**: Mức độ khớp phương sai giá.
- **Directional Accuracy — DA (%)**: Tỷ lệ dự báo đúng chiều tăng/giảm so với phiên gốc $P_t$.

## 7.3. Baseline Evaluation
Cả `LSTM` và `1D-CNN` được đặt trên cùng tập Holdout Test (`187` phiên) và cùng mốc thời gian xuất phát (`common_cohort`) với `Linear Regression` và `ARIMA(5,1,0)`. Không giả định Deep Learning mặc nhiên phải thắng ở mọi chân trời; phân tích rõ miền ưu thế (`LSTM` thắng ở `H=7 Direct` và `H=1/H=5 DA`, trong khi `ARIMA` mạnh ở độ bám sát ngắn hạn `H=1`).

## 7.4. Walk-Forward CV Evaluation (`Expanding` vs `Rolling` × `TH1` vs `TH2`)
Đánh giá đủ qua 3 Fold phát triển (`Fold 1..3`) và `Holdout Test` ở cả `H=1, 5, 7`, trực quan hóa bằng Heatmap 4×8 có phân vùng rõ `N/A (OLS/Stat)` cho mô hình không lặp trọng số.

## 7.5. Multi-step & Ablation Evaluation
- Đo sai số từng bước $h = 1 \dots 7$ để phát hiện tích tụ sai số của `Recursive`.
- Đối chiếu công bằng 3 Case Đầu vào (`1F log_return` vs `4F I(0)` vs `Close gốc C`) bằng cùng kiến trúc mạng và seed cố định.

## 7.6. Reproducibility & Acceptance Gates
- **Numerical Honesty**: Tuyệt đối không ngụy tạo chỉ số hay sửa ngưỡng đánh giá sau khi nhìn kết quả Test.
- **Kiểm thử phần mềm**: Bộ unit/integration test `pytest tests/ -q` vượt qua 100% (`96/96 passed`) các bài kiểm tra config, causal features, tensor shape contract, anti-leakage windowing, checkpoint roundtrip và metrics.

## 7.7. Limitations
- Thực nghiệm tập trung trên 1 cổ phiếu sàn HOSE (`CTR.VN`) trong giai đoạn 5 năm (`1,238` phiên); kết quả không đại diện cho mọi mã hay điều kiện thị trường khác.
- Giá cổ phiếu chịu tác động mạnh từ tin tức vĩ mô và dòng tiền ngoài dữ liệu giá lịch sử; dự án mang tính nghiên cứu định lượng, không phải khuyến nghị đầu tư tài chính.
