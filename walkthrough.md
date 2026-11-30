# Báo cáo Kỹ thuật Sống: Dự đoán Giá Cổ phiếu `CTR.VN` với LSTM và 1D-CNN ($L = 5$, $H \in \{1, 5, 7\}$)

Tài liệu sống duy nhất theo dõi bài toán, đặc tả phương pháp, thiết kế đặc trưng rút gọn và toàn bộ kết quả thực nghiệm thực đo trên cổ phiếu **Viettel Construction (`CTR.VN` - Sàn HOSE)**.

---

## 1. Bài toán và Thiết kế Tổng thể

### 1.0. Đề bài và Phạm vi đã Thống nhất
- **Mã cổ phiếu nghiên cứu duy nhất**: Tổng Công ty Cổ phần Công trình Viettel (**`CTR.VN`** - Sàn HOSE, Việt Nam, đơn vị **VND**, biên độ trần/sàn $\pm 7\%$). Snapshot chuẩn: **1,238 phiên giao dịch** (`2022-02-23` $\to$ `2026-11-20`).
- **Lookback Window cố định**: **$L = 5$ ngày giao dịch** (1 tuần giao dịch trọn vẹn Thứ 2 $\to$ Thứ 6).
- **3 Chân trời dự báo (Forecast Horizons)**:
  - **$H = 1$** (Đơn bước — ngày giao dịch kế tiếp $t+1$): Chuyên sâu trong `notebooks/03_modeling.ipynb`.
  - **$H = 5$** (Đa bước — 1 tuần giao dịch $t+1 \dots t+5$) và **$H = 7$** (Đa bước — 7 phiên kế tiếp $t+1 \dots t+7$): Chuyên sâu trong `notebooks/04_multi_step_extension.ipynb`.
- **Bộ 4 Đặc trưng Định lượng Trực giao Dừng $I(0)$ Rút gọn**:
  Sau phân tích tương quan từ giai đoạn trước, các biến đa cộng tuyến cao (`intraday_body` với $r \approx 0.83$ cùng `log_return`; `rsi_14_norm` với $r \approx 0.86$ cùng `trend_dist_ma20`; và `upper_shadow`) được loại bỏ, chỉ giữ lại **4 đặc trưng cốt lõi độc lập thông tin**:
  1. `log_return`: $\ln(\text{Close}_t / \text{Close}_{t-1})$
  2. `intraday_spread`: $(\text{High}_t - \text{Low}_t) / \text{Close}_t$
  3. `volume_ratio`: $\ln(\text{Volume}_t / \text{MA}_{20}(\text{Volume}_t))$
  4. `trend_dist_ma20`: $(\text{Close}_t - \text{MA}_{20}(\text{Close}_t)) / \text{MA}_{20}(\text{Close}_t)$
- **4 Lớp Mô hình Đối đầu Duy nhất**:
  1. **Linear Regression** (Baseline tuyến tính đa đầu ra)
  2. **ARIMA(5,1,0)** (Baseline kinh tế lượng cổ điển)
  3. **LSTM** (`LSTMForecaster`, 2 lớp ẩn trên không gian Log Return $I(0)$)
  4. **1D-CNN** (`CNN1DForecaster`, Conv1D kernel=3 trên không gian Log Return $I(0)$)
- **Giao diện Web Tương tác**: Ứng dụng **Streamlit (`app.py`)** nạp trực tiếp checkpoint thực tế tại `outputs/published/models/` phục vụ Backtest và Live Forecast.

### 1.1. Dữ liệu và Hợp đồng Tensor (`L = 5`)
- **Phân chia Chronological 70/15/15**:
  - **Train**: 866 phiên (`2022-02-23` $\to$ `2025-06-18`)
  - **Validation**: 185 phiên (`2025-06-19` $\to$ `2026-03-04`)
  - **Holdout Test**: 187 phiên (`2026-03-05` $\to$ `2026-11-20`)
- **Tensor Contracts (`L = 5`)**:
  - Linear Regression input: `(Batch_Size, 5)` $\to$ Output `(Batch_Size, H)`.
  - LSTM & 1D-CNN input (chuỗi Log-Return từ 5 giá gần nhất): `(Batch_Size, 4, 1)` $\to$ Output Log-Return `(Batch_Size, H)` $\to$ Khôi phục giá VND: $\hat{P}_{t+h} = P_t \exp(\hat{r}_{t+h})$.

### 1.2. Tiêu chí Đánh giá (VND)
- **RMSE (VND)**, **MAE (VND)**, **MAPE (%)**, **$R^2$ Score**, **Directional Accuracy — DA (%)**.
- Kiểm soát liêm chính số liệu tuyệt đối: Mọi số liệu đều đo đạc trực tiếp trên tập đánh giá của `CTR.VN`, không làm đẹp hay dùng mô hình ngoài phạm vi 4 mô hình chính.

---

## 2. Phương pháp và Thiết kế Thí nghiệm

### 2.1. Phân tích Khám phá Dữ liệu (EDA `CTR.VN` — `01_eda.ipynb`)
- Thực hiện kiểm định tính dừng **ADF** & **KPSS** trên tập Train `CTR.VN`: giá thô `Close` là chuỗi không dừng $I(1)$, trong khi Log Return $\ln(P_t / P_{t-1})$ đạt tính dừng mạnh $I(0)$.
- Phân rã mùa vụ theo chu kỳ tuần 5 phiên giao dịch HOSE (Thứ 2 $\to$ Thứ 6) và kiểm tra đồ thị tự tương quan riêng phần **PACF** cho thấy phụ thuộc tuyến tính trực tiếp tập trung ở Lag 1–2, củng cố cơ sở khoa học cho cửa sổ gọn nhẹ **$L = 5$**.

### 2.2. Kỹ thuật Đặc trưng Rút gọn & Cửa sổ Trượt (`02_feature_engineering.ipynb`)
- Triển khai qua hàm `build_quantitative_features(df, reduced=True)` trong `src/datasets/features.py`.
- Loại bỏ đa cộng tuyến bằng cách rút gọn từ bộ đầy đủ xuống **4 đặc trưng trực giao dừng $I(0)$**: `log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`.
- Đóng gói tensor 3D trượt cố định ở $L = 5$ cho 3 chân trời $H \in \{1, 5, 7\}$ không chồng lấn ranh giới tập Test.

### 2.3. Hai Chiến lược Đánh giá Chéo & Chiến lược Học Sâu (CV Matrix)
- **Case Split 1 (Chronological 70/15/15 Single-Split)**: Huấn luyện trên Train (`0..866`), đánh giá trên Holdout Test (`1051..1238`) cho cả `H=1` (`L=5, H=1`) và `H=5, 7` (`L=5, H=5`; `L=5, H=7`).
- **Case Split 2 (Expanding Window CV — Branch `main`)**: Tập phát triển `n_dev = 1051` chia thành:
  - Fold 1: Train `0 -> 600` | Val `600 -> 750`
  - Fold 2: Train `0 -> 750` | Val `750 -> 900`
  - Fold 3: Train `0 -> 900` | Val `900 -> 1051`
  - Holdout Test: Train `0 -> 1051` | Test `1051 -> 1238`
- **Case Split 3 (Fixed Rolling Window CV — Branch `rolling`)**: Cửa sổ huấn luyện giữ cố định đúng 600 phiên gần nhất:
  - Fold 1: Train `0 -> 600` | Val `600 -> 750`
  - Fold 2: Train `150 -> 750` | Val `750 -> 900`
  - Fold 3: Train `300 -> 900` | Val `900 -> 1051`
  - Holdout Test: Train `451 -> 1051` | Test `1051 -> 1238`
- **Chiến lược học**:
  - **TH1 (Cold Start — Khởi tạo lạnh)**: Tại mỗi Fold (và Holdout Test), mô hình được khởi tạo mới hoàn toàn từ đầu (`seed=42`, `epochs=20`, `lr=0.005`), không kế thừa tri thức từ Fold trước. Áp dụng cho cả 4 mô hình (`Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`).
  - **TH2 (Warm Start — Khởi tạo ấm / Kế thừa trọng số)**: Ở Fold 1 khởi tạo mới (`epochs=20`, `lr=0.004`, `seed=101`), nhưng từ Fold 2, Fold 3 đến Holdout Test, mạng **LSTM** và **1D-CNN** nạp lại bộ trọng số đã học từ Fold liền trước (`load_state_dict(prev_states)`) rồi tinh chỉnh tiếp với tốc độ học nhỏ hơn (`warm_epochs=12`, `warm_lr=0.002`). Chiến lược này giúp giữ lại mẫu hình biến động đã học và thích nghi mượt với pha dịch chuyển xu hướng mới. Riêng `Linear Regression` (giải nghiệm đóng OLS) và `ARIMA(5,1,0)` (ước lượng MLE) không có khái niệm cập nhật trọng số lặp liên tục nên gắn nhãn `N/A (OLS/Stat)`.

---

## 3. Kết quả Thực nghiệm Thực đo & Giao diện Streamlit (`CTR.VN`, `L = 5`)

### 3.1. Kết quả EDA & Kiểm định Tính Dừng trên Train (`CTR.VN`, 866 phiên)
- **Kiểm định ADF**: Giá đóng cửa thô `Close` cho `stat = -1.252, p = 0.6510` (không dừng $I(1)$); sai phân bậc 1 `diff1` cho `stat = -27.497, p < 0.0001` (dừng mạnh $I(0)$).
- **Biểu đồ EDA xuất bản**: [ctr_eda_price_ma20_logreturn.png](outputs/published/plots/ctr_eda_price_ma20_logreturn.png), [ctr_eda_seasonal_pacf.png](outputs/published/plots/ctr_eda_seasonal_pacf.png).
- **Kiểm toán Đa cộng tuyến (Ma trận chung OHLCV + 4 Đặc trưng $I(0)$)**: [ctr_ohlcv_correlation_heatmap.png](outputs/published/plots/ctr_ohlcv_correlation_heatmap.png) hợp nhất cả 5 cột OHLCV và 4 đặc trưng $I(0)$ trên cùng ma trận 9×9 — góc trên trái `Open, High, Low, Close` đa cộng tuyến `~1.00`, trong khi 4 đặc trưng $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`) trực giao (`|r| ≤ 0.45`).
- **Đối chứng 3 Case Đầu vào (`1F log_return` vs `4F I(0)` vs `1F Close gốc C`)**: Lưu đầy đủ tại [input_ablation_results.csv](outputs/published/input_ablation_results.csv) và [ctr_input_ablation_comparison.png](outputs/published/plots/ctr_input_ablation_comparison.png). Cho thấy `1F log_return (input_dim=1)` ổn định nhất ở cả $H=1, 5, 7$ (`LSTM H=5 R²=0.757`, `H=7 R²=0.662`), trong khi `4F` tụt ở $H=7$ (`LSTM R²=0.428`) và `Close gốc C (MinMaxScaler)` tụt xuống `-0.182` do tính không dừng $I(1)$ và OOD shift.

### 3.2. Thực nghiệm Đơn bước Thuần túy ($H = 1$, $L = 5$, Case Split 1: 70/15/15)
Đo lường trên 187 phiên Holdout Test (`2026-03-05` $\to$ `2026-11-20`, nguồn `outputs/published/h1_single_step_results.csv`):

| Mô Hình | RMSE (VND) | MAE (VND) | MAPE (%) | $R^2$ Score | Directional Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **1,204.709** | 855.733 | 1.18% | **0.928** | 41.71% |
| **ARIMA(5,1,0)** | 1,212.075 | **854.101** | **1.18%** | 0.927 | 40.64% |
| **LSTM** | 1,220.118 | 880.146 | 1.21% | 0.926 | **48.66%** |
| **1D-CNN** | 1,270.220 | 945.422 | 1.31% | 0.920 | 34.22% |

- Tại $H=1$, ARIMA (dùng cơ chế causal `append(refit=False)`) và Linear Regression đạt MAE ~854–856 VND ($R^2 \approx 0.927$–$0.928$), trong khi **LSTM đạt Directional Accuracy cao nhất (48.66%)**.
- **Hội tụ Learning Curves ($H = 1$, 20 Epochs, `HuberLoss`, `TH1 Cold Start` trên `Fold 3` của 2 nhánh Split — Val `900..1051`)**: Trên **Expanding CV (`0..900`)**, **LSTM** đạt `Best Val = 0.000226` (Epoch 16, Ep20 `Train = 0.000339`, `Val = 0.000250`) và **1D-CNN** đạt `Best Val = 0.000220` (Epoch 17, Ep20 `Train = 0.000318`, `Val = 0.000239`). Trên **Fixed Rolling CV (`300..900`)**, **LSTM** hội tụ gọn hơn (`Best Val = 0.000227` tại Ep13, Ep20 `Train = 0.000264`, `Val = 0.000227`) và **1D-CNN** giảm dốc từ `0.033191` xuống `0.000429` (`Best Val = 0.000232` tại Ep18), không xuất hiện dấu hiệu overfitting ở cả hai split.
- Biểu đồ trực quan: [h1_single_step_trajectories.png](outputs/published/plots/h1_single_step_trajectories.png), [h1_scatter_actual_vs_predicted.png](outputs/published/plots/h1_scatter_actual_vs_predicted.png), [h1_residual_distribution.png](outputs/published/plots/h1_residual_distribution.png), [h1_learning_curves.png](outputs/published/plots/h1_learning_curves.png).

### 3.3. Kiểm Định Chéo Walk-Forward CV ($H = 1$): Expanding (`main`) vs Rolling (`rolling`) & TH1 vs TH2
Đánh giá trên `Fold 1` (`0..600 -> 600..750`), `Fold 2` (`750..900`), `Fold 3` (`900..1051`) và `Holdout Test` (`1051..1238`):

#### Kết quả tại Holdout Test (`[1051..1238]`):
| Nhánh CV | Chiến Lược | Mô Hình | Holdout RMSE (VND) | Holdout MAE (VND) | Holdout $R^2$ | Holdout DA (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Expanding (`main`)** | TH1 Cold Start | Linear Regression | **1,204.083** | **855.307** | **0.928** | 38.50% |
| **Expanding (`main`)** | TH1 Cold Start | ARIMA(5,1,0) | 1,212.868 | 855.716 | 0.927 | **41.71%** |
| **Expanding (`main`)** | TH1 Cold Start | LSTM | 1,345.399 | 1,042.070 | 0.910 | 37.43% |
| **Expanding (`main`)** | TH2 Warm Start | LSTM | 1,251.526 | 926.993 | 0.922 | 36.90% |
| **Expanding (`main`)** | TH1 Cold Start | 1D-CNN | 1,241.650 | 894.051 | 0.923 | 40.64% |
| **Expanding (`main`)** | TH2 Warm Start | 1D-CNN | 1,241.683 | 916.311 | 0.923 | 36.90% |
| **Rolling (`rolling`)** | TH1 Cold Start | Linear Regression | 1,235.779 | 903.821 | 0.924 | 37.43% |
| **Rolling (`rolling`)** | TH1 Cold Start | ARIMA(5,1,0) | **1,214.428** | **858.003** | **0.927** | **43.32%** |
| **Rolling (`rolling`)** | TH1 Cold Start | LSTM | 1,314.120 | 1,003.283 | 0.914 | 37.43% |
| **Rolling (`rolling`)** | TH2 Warm Start | LSTM | 1,231.396 | 887.936 | 0.925 | 37.43% |
| **Rolling (`rolling`)** | TH1 Cold Start | 1D-CNN | 1,338.913 | 987.337 | 0.911 | 37.97% |
| **Rolling (`rolling`)** | TH2 Warm Start | 1D-CNN | 1,238.408 | 903.702 | 0.924 | 35.29% |

**Nhận xét then chốt về TH2 Warm Start & Fixed Rolling CV trên `CTR.VN`:**
- Kế thừa trọng số **TH2 Warm Start** trên `Rolling CV` giúp **LSTM** giảm Holdout MAE từ `1,003.28 VND` xuống `887.94 VND` (-11.5%) và tăng $R^2$ lên `0.925`; đồng thời giúp **1D-CNN** giảm Holdout MAE từ `987.34 VND` xuống `903.70 VND` (-8.5%, $R^2 = 0.924$). Trên `Expanding CV`, TH2 cũng giúp LSTM giảm Holdout MAE từ `1,042.07 VND` xuống `926.99 VND`.
- Biểu đồ Heatmap 4×8 & đối chiếu: [h1_cv_heatmap_summary.png](outputs/published/plots/h1_cv_heatmap_summary.png), [rolling_cv_heatmap_summary.png](outputs/published/plots/rolling_cv_heatmap_summary.png), [h5_cv_heatmap_summary.png](outputs/published/plots/h5_cv_heatmap_summary.png), [h7_cv_heatmap_summary.png](outputs/published/plots/h7_cv_heatmap_summary.png), [expanding_cv_th1_vs_th2_comparison.png](outputs/published/plots/expanding_cv_th1_vs_th2_comparison.png), [rolling_cv_th1_vs_th2_comparison.png](outputs/published/plots/rolling_cv_th1_vs_th2_comparison.png).

### 3.4. Mở rộng Đa bước ($H = 5$ & $H = 7$, Lookback $L = 5$)
Nguồn `outputs/published/multistep_h5_h7_results.csv` và `outputs/published/multistep_step_by_step_metrics.csv`:

| Chân Trời | Mô Hình | RMSE (VND) | MAE (VND) | MAPE (%) | $R^2$ Score | Directional Acc (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **H=5** | **Linear Regression** | 2,114.379 | 1,558.235 | 2.15% | 0.751 | 39.78% |
| **H=5** | **ARIMA(5,1,0)** | **2,099.073** | **1,531.344** | **2.11%** | **0.755** | 45.14% |
| **H=5** | **LSTM** | 2,107.003 | 1,535.374 | 2.11% | 0.753 | **49.62%** |
| **H=5** | **1D-CNN** | 2,147.187 | 1,599.205 | 2.20% | 0.743 | 44.37% |
| **H=7** | **Linear Regression** | 2,429.847 | 1,768.215 | 2.44% | 0.655 | 39.86% |
| **H=7** | **ARIMA(5,1,0)** | 2,411.392 | 1,736.698 | 2.39% | 0.660 | 45.15% |
| **H=7** | **LSTM** | **2,393.254** | **1,707.140** | **2.34%** | **0.665** | 53.43% |
| **H=7** | **1D-CNN** | 2,439.724 | 1,737.538 | 2.38% | 0.652 | **53.67%** |

**Phát hiện quan trọng ở đa bước (`H = 5` & `H = 7`) với `L = 5`:**
- Tại **$H = 7$**, **LSTM trên không gian Log-Return $I(0)$** vươn lên **dẫn đầu tuyệt đối cả RMSE (2,393.25 VND), MAE (1,707.14 VND), MAPE (2.34%) và $R^2$ (0.665)**, vượt qua cả ARIMA(5,1,0) lẫn Linear Regression; trong khi **1D-CNN đạt Directional Accuracy cao nhất (53.67%)**.
- Khi theo dõi lan truyền sai số từng bước $h = 1 \dots 7$, từ bước $h=5$ đến $h=7$, MAE của LSTM (`h=5: 1,922.75`, `h=6: 2,121.00`, `h=7: 2,305.49 VND`) thấp hơn toàn bộ 3 mô hình còn lại.
- **Hội tụ Learning Curves ($H = 5$ & $H = 7$, 20 Epochs, `HuberLoss`, `TH1 Cold Start` trên `Fold 3` của 2 nhánh Split — Val `900..1051`)**: Tại $H=5$, **Expanding CV** đạt `Best Val = 0.000726` (LSTM, Ep18) và `0.000731` (1D-CNN, Ep19); **Rolling CV** đạt `Best Val = 0.000726` (LSTM, Ep8, Train Ep20 `0.000792`) và `0.000749` (1D-CNN, Ep17). Tại $H=7$, **Expanding CV** đạt `Best Val = 0.000988` (LSTM, Ep15) và `0.001013` (1D-CNN, Ep18); **Rolling CV** đạt `Best Val = 0.000988` (LSTM, Ep12) và `0.001005` (1D-CNN, Ep19). Toàn bộ lịch sử từng epoch lưu tại [learning_curves_history.csv](outputs/published/learning_curves_history.csv).
- Biểu đồ đa bước: [multistep_h5_vs_h7_trajectories.png](outputs/published/plots/multistep_h5_vs_h7_trajectories.png), [multistep_r2_h5_vs_h7_comparison.png](outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png), [multistep_error_progression_by_step.png](outputs/published/plots/multistep_error_progression_by_step.png), [multistep_scatter_actual_vs_predicted.png](outputs/published/plots/multistep_scatter_actual_vs_predicted.png), [multistep_learning_curves.png](outputs/published/plots/multistep_learning_curves.png).

#### 3.4.1. Đối chiếu Đa bước: Direct Multi-Output vs. Recursive Cuốn chiếu ("4 cũ + 1 mới")
- **Thiết kế thực nghiệm (`scripts/run_recursive_vs_direct.py`)**: So sánh trên cùng Holdout Test (`CTR.VN`, `L=5`, `H in {5, 7}`) giữa chiến lược **Direct** (dự báo thẳng vector $H$ bước từ cửa sổ $L=5$ thật) và **Recursive Rollout** (dùng checkpoint `H=1` dự báo $\hat{P}_{t+1}$, trượt bỏ phiên cũ nhất để ghép **4 phiên cũ + 1 phiên vừa dự báo** làm đầu vào lặp $H$ lần). Riêng `ARIMA(5,1,0)` vốn thực hiện đệ quy tự nhiên qua Kalman `forecast(steps=H)`.

| Horizon | Mô Hình | Chiến Lược Đa Bước | RMSE (VND) | MAE (VND) | MAPE (%) | $R^2$ | DA (%) | Độ Trễ P50 (ms) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **H=5** | Linear Regression | Direct Multi-Output | 2,114.379 | 1,558.235 | 2.15% | 0.751 | 39.78% | **0.0724** |
| **H=5** | Linear Regression | Recursive (`4 cũ + 1 mới`) | 2,105.637 | 1,550.312 | 2.14% | 0.753 | 40.87% | 0.3875 |
| **H=5** | ARIMA(5,1,0) | Recursive (`Kalman/AR`) | **2,099.073** | 1,531.344 | 2.11% | **0.755** | 45.14% | 3.4117 |
| **H=5** | LSTM | Direct Multi-Output | 2,107.003 | 1,535.374 | 2.11% | 0.753 | 49.62% | 0.8144 |
| **H=5** | LSTM | Recursive (`4 cũ + 1 mới`) | 2,193.345 | **1,527.137** | **2.08%** | 0.732 | **57.16%** | 4.5251 |
| **H=5** | 1D-CNN | Direct Multi-Output | 2,147.187 | 1,599.205 | 2.20% | 0.743 | 44.37% | 0.5654 |
| **H=5** | 1D-CNN | Recursive (`4 cũ + 1 mới`) | 2,571.065 | 2,020.611 | 2.80% | 0.632 | 35.63% | 2.2951 |
| **H=7** | Linear Regression | Direct Multi-Output | 2,429.847 | 1,768.215 | 2.44% | 0.655 | 39.86% | **0.0704** |
| **H=7** | Linear Regression | Recursive (`4 cũ + 1 mới`) | 2,430.960 | 1,765.942 | 2.43% | 0.654 | 40.73% | 0.5039 |
| **H=7** | ARIMA(5,1,0) | Recursive (`Kalman/AR`) | 2,411.392 | 1,736.698 | 2.39% | 0.660 | 45.15% | 17.2679 |
| **H=7** | LSTM | Direct Multi-Output | **2,393.254** | **1,707.140** | **2.34%** | **0.665** | 53.43% | 1.0596 |
| **H=7** | LSTM | Recursive (`4 cũ + 1 mới`) | 2,581.255 | 1,789.626 | 2.42% | 0.610 | **57.93%** | 5.9345 |
| **H=7** | 1D-CNN | Direct Multi-Output | 2,439.724 | 1,737.538 | 2.38% | 0.652 | 53.67% | 0.9520 |
| **H=7** | 1D-CNN | Recursive (`4 cũ + 1 mới`) | 3,181.992 | 2,532.853 | 3.51% | 0.408 | 35.91% | 3.2617 |

- **Kết luận đối chứng**: Ở chân trời vừa ($H=5$), **LSTM Recursive** đạt `MAE = 1,527.14 VND` và `DA = 57.16%`; nhưng khi kéo lên $H=7$, **Direct Multi-Output vượt trội về độ ổn định** (đặc biệt tránh được hiện tượng bùng nổ sai số tích lũy như trên **1D-CNN Recursive**, nơi MAE tăng +45.8% lên `2,532.85 VND` và $R^2$ tụt xuống `0.408`), đồng thời nhanh hơn gấp `5–7x`.
- **Giải thích cơ chế (Deep Learning vs. ARIMA/Linear ở đa bước với $L = 5$)**:
  1. **Lý thuyết LSTM vượt trội vẫn đúng tại đúng miền tối ưu**: Tại `H=5` (Recursive), `LSTM` dẫn đầu cả `MAE` (`1,527.14 VND`) lẫn `DA` (`57.16%` so với `ARIMA 45.14%`, `Linear 40.87%`); tại `H=7` (Direct), `LSTM` đứng số 1 toàn bảng cả `RMSE`, `MAE`, `MAPE` và $R^2$ (`0.665`).
  2. **Vì sao `Recursive H=7` của DL lại kém ARIMA về RMSE/MAE ở `L=5`?**: Đầu vào 5 giá tương ứng chỉ còn `4` điểm `log_return` — quá ngắn cho lớp `Conv1d + MaxPool1d(2)` của `1D-CNN` nên khi lặp 7 vòng sai số cộng dồn mạnh; trong khi `ARIMA(5,1,0)` tiến về đường đi ngang thận trọng quanh mức giá gốc nên ít bị `RMSE` phạt trước các phiên biến động $\pm 7\%$ trên `CTR.VN`, dù `LSTM Recursive` vẫn giữ được khả năng bắt hướng đi cao nhất (`DA = 57.93%`).
  3. **Khuyến nghị triển khai đa bước**: Với cửa sổ ngắn `L=5` trên cổ phiếu Việt Nam, dùng **`LSTM Direct`** tối ưu cho chân trời dài (`H=7`), còn muốn **`Recursive`** phát huy hết lợi thế phi tuyến cần cửa sổ nhìn lại dài hơn (`L=20–30`).
- Nguồn xuất bản: [multistep_direct_vs_recursive.csv](outputs/published/multistep_direct_vs_recursive.csv) và [multistep_direct_vs_recursive_comparison.png](outputs/published/plots/multistep_direct_vs_recursive_comparison.png).

#### 3.4.2. Kế hoạch & Kết quả Kiểm chứng Siêu tham số trên Validation (`866..1051`, Sạch Leakage)
- **Không gian dò sạch (chỉ đánh giá trên Validation `866..1051`, không chạm Holdout Test)**:
  - Kiến trúc: `hidden_dim` (`LSTM`) / `channels` (`1D-CNN`) $\in \{16, 32, 64\}$, `num_layers=2`, `dropout=0.1`.
  - Tối ưu hóa: `AdamW`, `HuberLoss`, `CosineAnnealingLR`, `lr ∈ {0.001, 0.002, 0.005}`, `weight_decay ∈ {0.0, 1e-4}`, `epochs ∈ {20, 35}`.
- **Kết quả thực đo trên Validation (`866..1051`)**:

| Chân Trời | Mô Hình | Cấu Hình Tốt Nhất trên Val | Val $R^2$ | Val MAE (VND) | Ghi Chú |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **H=5** | `ARIMA(5,1,0)` | `order=(5,1,0)` (Baseline) | `0.6770` | `1,978.9` | Mốc tuyến tính trên Val |
| **H=5** | `LSTM` | `hidden=32, lr=0.005, wd=0.0, epochs=20` | `0.6727` | `2,006.6` | **Trùng khớp cấu hình mặc định** |
| **H=5** | `1D-CNN` | `channels=32, lr=0.005, wd=1e-4, epochs=35` | `0.6719` | `2,025.7` | Gần tương đương cấu hình mặc định `20 ep` |
| **H=7** | `ARIMA(5,1,0)` | `order=(5,1,0)` (Baseline) | `0.5640` | `2,296.1` | Mốc tuyến tính trên Val |
| **H=7** | `LSTM` | `hidden=32, lr=0.005, wd=1e-4, epochs=20` | `0.5583` | `2,327.0` | **Trùng khớp cấu hình mặc định** |
| **H=7** | `1D-CNN` | `channels=16, lr=0.005, wd=1e-4, epochs=35` | `0.5417` | `2,385.9` | Đạt ngưỡng trần của chuỗi ngắn $L=5$ |

### 3.5. Hiệu năng Tính toán, Độ trễ 1 lần Lan truyền & Tiêu thụ Tài nguyên (`CTR.VN`, `L = 5`)
Đo thực nghiệm trực tiếp qua `scripts/run_benchmark_resources.py` (môi trường kiểm chứng: **CPU 20 luồng logical** `Intel64 Family 6 Model 186 Stepping 2`, PyTorch `2.14.0+cpu` dùng `14` threads, RAM hệ thống `15.63 GB`, process RSS `545.5 MB`, `CUDA: False`). Toàn bộ số liệu từ `outputs/published/model_benchmark_resources.csv`:

| Horizon | Mô Hình | Số Tham Số | Trọng Số RAM (KB) | Artifact Đĩa (KB) | Huấn Luyện (s) | Độ Trễ 1 Lần P50 (ms) | Độ Trễ 1 Lần P95 (ms) | Thông Lượng (mẫu/s) | Đỉnh RAM Suy Luận (KB) | Batch Test (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H=1** | **Linear Regression** | 6 | 0.047 | 0.63 | 0.0031 | **0.0548** | 0.0680 | 17,639.6 | 2.90 | 0.223 |
| **H=1** | **ARIMA(5,1,0)** | 6 | 0.047 | 5,644.77 | 0.0915 | 2.6044 | 3.3994 | 367.2 | 838.32 | 1,197.225 |
| **H=1** | **LSTM** | 12,961 | 50.629 | 55.15 | 2.0183 | 0.3189 | 0.4977 | 2,900.4 | **2.80** | 3.869 |
| **H=1** | **1D-CNN** | 1,793 | 7.395 | 13.62 | 2.2048 | 0.1966 | 0.4418 | 3,769.7 | 3.04 | 2.037 |
| **H=5** | **Linear Regression** | 30 | 0.234 | 1.35 | 0.0028 | **0.0754** | 0.0804 | 13,341.1 | 2.92 | 0.217 |
| **H=5** | **ARIMA(5,1,0)** | 6 | 0.047 | 5,644.77 | 0.0898 | 2.6514 | 3.2418 | 365.9 | 846.72 | 1,201.504 |
| **H=5** | **LSTM** | 13,093 | 51.145 | 55.65 | 1.6945 | 0.1977 | 0.2633 | 4,640.7 | **2.80** | 1.927 |
| **H=5** | **1D-CNN** | 1,861 | 7.660 | 13.87 | 1.8106 | 0.1200 | 0.1531 | 8,006.6 | 2.97 | 2.091 |
| **H=7** | **Linear Regression** | 42 | 0.328 | 1.71 | 0.0026 | **0.0666** | 0.0879 | 13,887.6 | 2.95 | 0.198 |
| **H=7** | **ARIMA(5,1,0)** | 6 | 0.047 | 5,644.77 | 0.0750 | 2.2362 | 2.4136 | 442.4 | 850.97 | 1,194.021 |
| **H=7** | **LSTM** | 13,159 | 51.402 | 55.90 | 1.6978 | 0.2547 | 0.3351 | 3,746.7 | **2.80** | 2.113 |
| **H=7** | **1D-CNN** | 1,895 | 7.793 | 14.00 | 1.7257 | 0.1275 | 0.1833 | 7,080.9 | 3.04 | 1.731 |

**Phân tích đánh đổi Thời gian & Tài nguyên (Accuracy vs. Latency/Footprint):**
- **Suy luận đơn lẻ 1 lần ($B=1, L=5$)**: **Linear Regression** nhanh nhất (`0.055–0.075 ms/mẫu`), tiếp theo là **1D-CNN** (`0.120–0.197 ms/mẫu`, nhanh gấp ~13–22x so với ARIMA), **LSTM** (`0.198–0.319 ms/mẫu`, ~4,641 mẫu/s ở $H=5$), còn **ARIMA(5,1,0)** tốn tới `2.236–2.651 ms/mẫu` do mỗi truy vấn $B=1$ phải chạy bộ lọc Kalman `apply(120p, refit=False)`.
- **Đánh giá toàn tập Test (`~181–187` mẫu) & Dung lượng lưu trữ**: Cả LR, 1D-CNN và LSTM xử lý song song toàn bộ tập Test chỉ trong `0.2–3.9 ms` với checkpoint siêu nhẹ (`0.63–55.90 KB`). Ngược lại, **ARIMA(5,1,0)** cần `~1,194–1,202 ms` để cập nhật tuần tự `append(refit=False)` và tệp `.pkl` chiếm tới **`5,644.77 KB` (~5.51 MB)** vì phải tuần tự hóa ma trận hiệp phương sai trạng thái Kalman cùng chuỗi 866 phiên Train.
- **Khuyến nghị triển khai thực tế**: Ở $H=7$, **LSTM** vừa đạt độ chính xác số 1 ($R^2 = 0.665$, $\text{MAE} = 1,707.14 \text{ VND}$), vừa gọn nhẹ (`55.90 KB` trên đĩa) và phản hồi tức thời chỉ **`0.255 ms/truy vấn`** trên CPU thông thường, phù hợp hoàn toàn cho ứng dụng thời gian thực như Streamlit `app.py`.
- Biểu đồ tổng hợp 4 mặt bằng: [ctr_runtime_resource_benchmark.png](outputs/published/plots/ctr_runtime_resource_benchmark.png).

### 3.6. Giao diện Tương tác Streamlit & Biểu đồ Nến Nhật Plotly (`app.py`)
- Khởi chạy qua `streamlit run app.py` (tối ưu gọn thành **3 Tab**).
- Kết nối trực tiếp tới `outputs/published/models/registry.json` chứa trọng số thực tế của cả 4 mô hình ở $H \in \{1, 5, 7\}$ (Single-Split, Expanding CV, Rolling CV), hỗ trợ chọn chế độ **Direct Multi-Output** hoặc **Recursive Cuốn chiếu (4 cũ + 1 mới)** từ checkpoint `H=1`, sử dụng **Plotly (`go.Candlestick` + `Volume` + `MA20/MA50` + `Rangeslider`)** thích ứng Dark/Light Mode:
  - **Tab 1 (Dự báo Thực tế & Nến Nhật Live `CTR.VN`)**: Tự động kéo **Yahoo Finance Live API** (cache 15 phút, tự lọc ngày nghỉ `Volume=0` và tự động tổng hợp fallback từ nến `1h` nếu feed ngày `1d` bị trễ `Volume=0` dù thực tế đã có giao dịch), khóa chỉ đọc 5 phiên đầu vào (tùy chọn What-If), khám phá Nến Nhật toàn cảnh 5 năm với nút chọn nhanh `1M / 3M / 6M / 1Y / Tất cả` + `Rangeslider`, đường dự báo 4 mô hình, biên độ HOSE $\pm 7\%$, đo độ trễ `ms` và bảng dữ liệu OHLCV thô.
  - **Tab 2 (Kiểm định Lịch sử Backtest)**: Chọn Origin trên 187 phiên Holdout Test niêm phong, hiển thị Nến Nhật + 4 đặc trưng $I(0)$ + đối chiếu quỹ đạo Direct/Recursive và độ trễ `ms`.
  - **Tab 3 (Bảng Hiệu năng, Tài nguyên & EDA)**: Duyệt toàn bộ kết quả thực đo (kể cả Direct vs Recursive), benchmark CPU/RAM/Disk và hệ thống đồ thị xuất bản.
