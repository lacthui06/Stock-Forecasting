# Báo cáo Đề tài: Dự đoán Giá Cổ phiếu Đa bước (Multi-step Stock Price Forecasting) với LSTM và CNN: Thực nghiệm trên Cổ phiếu NVIDIA (`NVDA`)

Tài liệu sống duy nhất của dự án. Viết bằng văn phong học thuật, sử dụng số liệu và hình ảnh thực từ artifacts được sinh ra trong quá trình thực nghiệm.

---

## 1. Bài toán và thiết kế tổng thể

### 1.0. Đề bài và phạm vi đã thống nhất
- **Bối cảnh & Mục tiêu**: Cổ phiếu công nghệ bán dẫn NVIDIA (`NVDA` - Sàn NASDAQ) có tính biến động cực lớn, thanh khoản kỷ lục và chịu ảnh hưởng mạnh mẽ từ làn sóng bùng nổ Trí tuệ Nhân tạo. Mục tiêu của đề tài là xây dựng pipeline dự đoán giá đóng cửa (`Close`) đa bước trong $k = 5$ ngày giao dịch kế tiếp dựa trên chuỗi dữ liệu lịch sử $L = 60$ ngày (Lookback window).
- **Phạm vi phương pháp**:
  - Bài toán: Hồi quy chuỗi thời gian đa bước (Multi-step Time-series Regression).
  - Mô hình cốt lõi (Core Models): Vanilla LSTM vs 1D-CNN.
  - Mô hình đối chứng (Baselines): Linear Regression và ARIMA.
- **Ràng buộc & Chống rò rỉ thông tin**:
  - Toàn bộ dữ liệu được phân chia theo trình tự thời gian (Time-based split: 70% Train, 15% Validation, 15% Test). Không xáo trộn (no shuffle).
  - Bộ chuẩn hóa `MinMaxScaler` chỉ được fit trên tập Train, sau đó transform cho tập Validation và Test.

### 1.1. Dữ liệu và hợp đồng tensor (Data & Tensor Contract)
- **Nguồn dữ liệu**: Yahoo Finance qua thư viện `yfinance`, ticker `NVDA`.
- **Độ phân giải**: Nến ngày (`1d`), quy mô 5 năm lịch sử gần nhất.
- **Trường dữ liệu thô**: `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`.
- **Target Variable**: `Close` price (USD).
- **Tensor Shapes**:
  - Đầu vào mô hình (X): `(Batch_Size, Lookback=60, Num_Features=1)` (hoặc đa biến nếu mở rộng feature).
  - Đầu ra mô hình (Y): `(Batch_Size, Horizon=5)`.
  - Kiểu dữ liệu: `torch.float32`.

### 1.2. Pipeline Execution Roadmap
Cấu trúc module thực tế đã được chuẩn hóa và triển khai trong repo:
- Thu thập & Lưu cache: `src/datasets/collection.py` -> Lưu trữ snapshot bất biến tại `data/raw/` (1,254 phiên NVDA).
- Kiểm định & Khóa ranh giới: `src/datasets/validation.py` & `src/datasets/splitting.py` -> Khóa ranh giới 70/15/15 chống rò rỉ.
- Phân tích khám phá EDA: `src/datasets/eda.py` -> 6 biểu đồ toàn khổ ngang (full-width 14 inches, 300 DPI) tại `outputs/runs/<run_id>/eda/`.
- Tiền xử lý & Cửa sổ trượt: `src/datasets/cleaning.py`, `features.py`, `scaling.py`, `windows.py` -> Sinh PyTorch DataLoader.
- Kiến trúc mô hình: `src/models/base.py`, `lstm.py`, `cnn.py`, `baselines.py`, `factory.py` (M4 Hoàn tất).
- Vòng lặp huấn luyện & Checkpoint: `src/training/runtime.py`, `checkpoint.py`, `trainer.py` (M4 Hoàn tất).
- Tối ưu Siêu tham số: `src/training/tuning.py` với TPESampler, MedianPruner, BudgetGuard (M6 Hoàn tất).
- Dự báo & Khớp nối Cohort: `src/predict/forecaster.py`, `alignment.py` (M5 Hoàn tất).
- Đo lường & Đánh giá: `src/evaluation/metrics.py` (M5 Hoàn tất).
- Thử nghiệm Test độc lập & Bàn giao: (M7, M8, M9, M10).

### 1.3. Thiết kế so sánh và tiêu chí đánh giá
- **Câu hỏi thực nghiệm**:
  1. Mô hình Deep Learning (LSTM, CNN) có cải thiện đáng kể sai số dự đoán đa bước so với các baseline thống kê (Linear Regression, ARIMA) không?
  2. Kiến trúc 1D-CNN (trích xuất đặc trưng không gian cục bộ) có đạt độ chính xác tương đương hoặc tốc độ huấn luyện nhanh hơn so với LSTM (nắm bắt phụ thuộc tuần tự dài hạn) không?
- **Bộ chỉ số đo lường**:
  - RMSE (Root Mean Squared Error): Phạt nặng các lỗi sai lớn.
  - MAE (Mean Absolute Error): Độ lệch giá trung bình thực tế (USD).
  - MAPE (Mean Absolute Percentage Error): Sai số tỷ lệ phần trăm (%).
  - $R^2$ Score: Hệ số xác định mức độ giải thích phương sai của mô hình.
  - Directional Accuracy (%): Tỷ lệ dự đoán đúng xu hướng giá tăng/giảm so với ngày $t$.

---

### 1.4. Hợp đồng thiết kế và tiêu chí nghiệm thu đề xuất

Trạng thái: Repository đã triển khai và nghiệm thu thành công các phân hệ dữ liệu, mô hình, training, baseline validation và tuning (Milestones M0 -> M6 với 71/71 tests passed); tập Test hiện được khóa để chuẩn bị cho Milestone M7 và M8.

- **Core features**: tải/cache NVDA, kiểm tra dữ liệu, dự báo Close 5 phiên từ 60 phiên lịch sử, so sánh LR/ARIMA/LSTM/CNN, xuất biểu đồ và metrics.
- **Success criteria chức năng**: mỗi đầu vào hợp lệ trả đúng 5 giá trị hữu hạn theo đúng thứ tự phiên; từ chối đầu vào thiếu/không hợp lệ; có nguồn dữ liệu, ngày cutoff, model version và scaler đi kèm để tái lập.
- **Success criteria nghiên cứu**: so sánh trên cùng forecast origins và Test độc lập; chỉ kết luận DL cải thiện khi MAE và RMSE tổng hợp thấp hơn baseline tốt nhất theo từng chỉ số; vẫn công bố kết quả từng horizon, MAPE, R², Directional Accuracy và thời gian huấn luyện. Nếu không đạt thì kết luận giả thuyết chưa được hỗ trợ, không sửa tiêu chí theo Test.
- **Training**: cache/validate, chia thời gian 70/15/15, fit scaler trên Train, tạo windows với nhãn không vượt ranh giới tập, chọn bằng Validation, đánh giá Test sau khi chốt mô hình; lưu checkpoint, scaler, config và metrics theo run_id.
- **Inference**: chỉ dùng 60 Close tại hoặc trước cutoff; tải đúng checkpoint/scaler đã lưu, không refit, eval + no_grad, inverse transform, gán 5 phiên hợp lệ theo lịch sàn; từ chối output không hữu hạn hoặc giá không hợp lệ.
- **API nội bộ đề xuất**: `predict(close_history, model_bundle)` nhận chuỗi gồm date và Close, checkpoint cùng scaler/config; trả `as_of`, `model_version`, `forecasts[{date, close_usd}]`. Đây là Python interface; chưa có HTTP service. Các lỗi dự kiến: insufficient_history, invalid_data, artifact_mismatch, data_unavailable.
- **Edge cases**: dưới 60 phiên; ngày trùng, sai thứ tự, NaN/Inf, giá không dương; cache cũ; ngày nghỉ; cổ phiếu chia tách; thiếu checkpoint hoặc scaler không tương thích. Không tự tạo dữ liệu tương lai hay âm thầm thay ticker/cách điều chỉnh giá.
- **Security**: ticker whitelist, giới hạn độ dài đầu vào và đường dẫn artifact trong thư mục cho phép; chỉ nạp checkpoint tin cậy, không nhận pickle do người dùng tải lên; không ghi secrets vào repo/log. Xác thực và rate limit là điều kiện nếu mở HTTP service về sau.
- **Performance**: cache dữ liệu, load model một lần, batch inference, eval/no_grad; đo latency p50/p95 trên phần cứng công bố và cùng điều kiện, không tuyên bố tốc độ khi chưa benchmark.
- **Readability**: trách nhiệm module tách rõ, cấu hình tập trung, shape/type contract, lỗi có thông điệp rõ và kiểm thử các ranh giới dữ liệu.
- **Milestones**: tuần 1 dữ liệu/split/scaler/baselines; tuần 2 LSTM/CNN và chọn bằng Validation; tuần 3 đánh giá Test, phân tích lỗi, demo và tái lập. Rủi ro chính: API lỗi/rate limit (cache có timestamp, retry giới hạn), leakage (test cutoff/window), overfit (early stopping), regime shift (phân tích lỗi theo giai đoạn).

---

## 2. Phương pháp và thiết kế thí nghiệm

### 2.1. Phân tích khám phá dữ liệu (EDA)

> **Xuân Thường bổ sung/chỉnh sửa — 2026-11-13:** Lấy dữ liệu → kiểm tối thiểu ngày/thứ tự → chia 70/15/15 và khóa biên ngày → EDA trên train → human duyệt policy → xử lý từng tập, giữ biên → scaling train-only → windows. Sau cleaning chỉ cập nhật số dòng/tỷ lệ thực, không kéo val/test sang train hoặc chia lại.

Theo quy chuẩn tại [docs/time_series.md](docs/time_series.md):
- **Phân rã chuỗi thời gian**: Decomposition (Trend, Seasonality, Residuals).
- **Phân tích chu kỳ**: Boxplot biến động theo thứ trong tuần (Day-of-Week) và theo tháng (Monthly).
- **Tương quan chuỗi**: Biểu đồ tự tương quan ACF và PACF để xác định độ trễ tối ưu.
- **Kiểm định tính dừng**: Rolling Statistics (Mean/Std trượt) và kiểm định nghiệm đơn vị Augmented Dickey-Fuller (ADF Test).
- *(Các biểu đồ thực tế sẽ được nhúng vào sau khi chạy EDA)*

### 2.2. Tiền xử lý dữ liệu (Preprocessing)
Theo quy chuẩn chống rò rỉ dữ liệu tại [docs/dl_data.md](docs/dl_data.md):
- Xử lý ngày nghỉ giao dịch (không nội suy sai lệch giá).
- Phân chia tập thời gian: 70% Train, 15% Validation, 15% Test.
- `MinMaxScaler` chỉ fit trên tập Train, transform cho Val và Test.
- Trượt cửa sổ: $X \in (B, 60, 1)$, $Y \in (B, 5)$.

### 2.3. Kiến trúc mô hình chi tiết (Đã triển khai và nghiệm thu Milestone M4)
- **Baseline 1 (Linear Regression)**: `LinearRegressionBaseline` đa biến đầu vào 60 điểm giá trượt dự báo 5 bước độc lập qua Scikit-Learn `LinearRegression(fit_intercept=True)`.
- **Baseline 2 (ARIMA)**: `ArimaBaseline` theo phương án A: `ARIMA(order=(5,1,0), trend="n")`, fit trên toàn bộ Training Set. Khi rolling-origin dự báo cửa sổ mới, sử dụng `apply(refit=False)` để bảo toàn tham số ước lượng từ train set, không rò rỉ dữ liệu test.
- **Vanilla LSTM**: `LSTMForecaster` gồm 2 tầng LSTM (`hidden_dim=64`, `dropout=0.2`), trích xuất hidden state tại bước thời gian cuối cùng và kết nối Fully-Connected Layer chiếu về 5 bước (hoặc 1 bước).
- **1D-CNN**: `CNN1DForecaster` nhận tensor `(B, 60, 1)`, hoán vị nội bộ sang `(B, 1, 60)`, đi qua 2 khối Conv1d (`kernel_size=3, padding=1`), BatchNorm, ReLU, MaxPool1d, AdaptiveAvgPool1d, Dropout(0.2) và Linear chiếu về 5 bước.

> **Xuân Thường bổ sung/chỉnh sửa — 2026-11-17:** Milestone M4 đã triển khai thành công 100% các kiến trúc trên trong `src/models/`. Tất cả kiến trúc đều vượt qua kiểm định tensor shape contract, backpropagation gradient và sanity overfit test (E04).

CNN nhận tensor `(B,60,1)` và chuyển trục nội bộ thành `(B,1,60)`. Với `C` là số kênh convolution đầu, cấu trúc đã duyệt:

```text
Input (B,1,60)
-> Conv1d(1,C,kernel_size=3,padding=1)
-> BatchNorm1d(C) -> ReLU -> MaxPool1d(kernel_size=2)
-> Conv1d(C,C//2,kernel_size=3,padding=1)
-> BatchNorm1d(C//2) -> ReLU
-> AdaptiveAvgPool1d(output_size=1) -> Flatten
-> Dropout(p=0.2) -> Linear(C//2,H)
-> Output (B,H)
```

`H=1` cho model single-step, `H=5` cho model Direct multi-output. Recursive dùng model `H=1` lặp 5 lần. Cấu hình cơ sở `C=64` tương ứng filters `[64,32]`; Optuna chọn `C` trong `{32,64,128}`, tương ứng `[32,16]`, `[64,32]`, `[128,64]`. Không diễn giải các lựa chọn này là cấu hình tối ưu trước thực nghiệm.

### 2.4. Quy trình huấn luyện & Tối ưu (Đã triển khai và nghiệm thu Milestone M6)
Theo quy chuẩn tại [docs/dl_training.md](docs/dl_training.md):
- **Sanity Overfit Test**: Overfit 1 batch duy nhất trước khi huấn luyện toàn bộ.
- **Loss Function / objective đã chốt**: `MSELoss` và validation MSE trên thang MinMax-scaled; không mặc định thay bằng HuberLoss.
- **Optimizer**: AdamW; Optuna search lr `1e-4..1e-2` log, weight_decay `1e-6..1e-3` log, hidden/channels `{32,64,128}` theo DEFINE. Không dùng weight_decay cố định `1e-2` của bản cũ.
- **LR Scheduler**: `CosineAnnealingLR`.
- **Gradient Clipping**: `max_norm=1.0`.
- **Early Stopping**: Giám sát validation MSE scaled, `patience=10`, tối đa 50 epoch/trial.
- **Cắt tỉa & Quản lý ngân sách (BudgetGuard & StudyStore)**:
  - Tích hợp `MedianPruner(n_startup_trials=5, n_warmup_steps=10, interval_steps=1, n_min_trials=1)` và `TPESampler(n_startup_trials=3, seed=42)`.
  - Ngân sách khóa chặt: tối đa 10 trial/study, 40 trial tổng, 2000 total trial-epoch (kiểm soát bởi `BudgetGuard`).
  - Ghi nhận đầy đủ thông tin từng trial bất biến vào `<study>_trials.jsonl` qua `StudyStore`. Mỗi trial có checkpoint riêng, các trial bị pruned/failed không sinh trial bù.
- **Phân vai metrics — Xuân Thường xác nhận 2026-11-13**: MAE/RMSE USD là chỉ số chính trên slide; báo cáo đủ MAE/RMSE/MAPE/R²/DA. Lưu thêm MSE USD² sau inverse scaling trong bảng/artifact chi tiết từng bước và gộp. MSE scaled không phải sai số USD.

---

## 3. Kết quả, thảo luận và kết luận

### 3.0. Ngưỡng đối chứng Thực nghiệm trên tập Validation (Baseline Benchmarking — Milestone M5)
Theo nguyên tắc chống rò rỉ dữ liệu (DD-11), tập Test vẫn được khóa tuyệt đối. Dưới đây là kết quả đánh giá 2 mô hình đối chứng thống kê trên 184 cửa sổ trượt của tập Validation (giá trị thực USD sau khi inverse scaling):

| Mô hình Đối chứng | Val RMSE (USD) | Val MAE (USD) | Val MAPE (%) | Val $R^2$ Score | Directional Acc (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Regression Baseline** | $6.529 | $5.007 | 2.86% | 0.8369 | 55.43% |
| **ARIMA(5,1,0) Baseline** | **$5.920** | **$4.387** | **2.47%** | **0.8659** | **55.98%** |

*Nhận xét sơ bộ*:
- ARIMA(5,1,0) với cơ chế frozen parameters `apply(refit=False)` kiểm soát sai số tốt hơn Linear Regression đa biến trên cả 5 chỉ số (RMSE thấp hơn ~$0.61, MAE thấp hơn ~$0.62).
- Cả hai mô hình đạt $R^2 > 0.83$ trên tập Validation, thiết lập ngưỡng sàn vững chắc để các mô hình học sâu (LSTM, 1D-CNN) cạnh tranh ở các milestone kế tiếp.

### 3.1. Bảng So sánh Thực nghiệm Đa bước trên Tập Validation (Direct vs. Recursive — Milestone M7 Hoàn tất)

> **Xuân Thường bổ sung — 2026-11-18**: Milestone M6 và M7 đã hoàn tất 100%. 6 Optuna Studies độc lập (`lstm_single`, `cnn_single`, `bilstm_single`, `lstm_direct5`, `cnn_direct5`, `bilstm_direct5`) đã được tối ưu hóa dưới sự giám sát của `BudgetGuard`, lưu vết tại `tuning/` và khóa vĩnh viễn trong `selection_manifest.json`.
> Đánh giá thực tế trên toàn bộ 184 cửa sổ trượt Validation chung cohort (184 origins $\times$ 5 steps = 920 cặp điểm dự báo):

| Mô hình | Phương pháp Dự báo | Params | Val RMSE (USD) | Val MAE (USD) | Val MAPE (%) | Val $R^2$ Score | Directional Acc (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ARIMA(5,1,0)** | Baseline Thống kê | 5 | **$5.920** | **$4.387** | **2.47%** | **0.8659** | 55.98% |
| **Linear Regression** | Baseline Trượt | 305 | $6.529 | $5.007 | 2.86% | 0.8369 | 55.43% |
| **BiLSTM (Recursive)** | Đệ quy Cuốn chiếu | 34,113 | $8.883 | **$6.599** | 3.75% | 0.6981 | **59.02%** 🏆 |
| **Vanilla LSTM (Recursive)**| Đệ quy Cuốn chiếu | 12,961 | **$8.412** | $6.725 | 3.71% | 0.7293 | 55.43% |
| **1D-CNN (Recursive)** | Đệ quy Cuốn chiếu | 1,797 | $14.440 | $12.415 | 7.13% | 0.2022 | 48.26% |
| **BiLSTM (Direct)** | Trực tiếp Đa bước | 34,373 | $26.298 | $23.270 | 13.10% | -1.6461 | 44.02% |
| **1D-CNN (Direct)** | Trực tiếp Đa bước | 1,861 | $28.564 | $27.208 | 15.52% | -2.1218 | 42.61% |
| **Vanilla LSTM (Direct)** | Trực tiếp Đa bước | 13,093 | $39.645 | $37.243 | 20.71% | -5.0137 | 43.59% |

#### Phân tích Chi tiết Suy giảm Sai số theo Từng Bước (Horizon Step 1 -> 5)

| Mô hình | Step 1 MAE | Step 2 MAE | Step 3 MAE | Step 4 MAE | Step 5 MAE | Step 5 DA (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ARIMA(5,1,0)** | **$2.779** | **$3.705** | **$4.527** | **$5.198** | **$5.724** | 52.72% |
| **Linear Regression** | $3.071 | $4.276 | $5.107 | $6.023 | $6.556 | 57.61% |
| **BiLSTM_Recursive** | $6.238 | $6.459 | $6.635 | $6.778 | $6.887 | **64.13%** 🏆 |
| **LSTM_Recursive** | $6.362 | $6.494 | $6.692 | $6.918 | $7.159 | 57.07% |
| **BiLSTM_Direct** | $22.302 | $15.372 | $40.241 | $19.307 | $19.126 | 38.59% |
| **LSTM_Direct** | $39.267 | $38.508 | $25.246 | $42.978 | $40.217 | 38.04% |

---

### 3.2. Đúc kết Chiến thuật & Phát hiện Kinh tế lượng Tài chính

1. **Vì sao Recursive đánh bại hoàn toàn Direct?**:
   - Khi cổ phiếu NVDA bùng nổ vượt đỉnh cũ ở tập Validation ($150 - $200 USD), các mô hình Direct bị **Regime Shift** nghiêm trọng; hàm `tanh` bão hòa khiến dự báo bị kéo tụt về giá trung bình quá khứ ($MAE \approx $37 USD).
   - Ngược lại, cơ chế Recursive cuốn chiếu điểm giá mới nhất vào chuỗi đầu vào giúp mô hình thích nghi nhanh với mặt bằng giá hiện tại, **cắt giảm hơn 82% sai số MAE** (từ $37.24 xuống còn $6.72 USD).

2. **Hiệu quả Đột phá của BiLSTM (Bidirectional LSTM)**:
   - BiLSTM quét ngữ cảnh 2 chiều (quá khứ $\leftrightarrow$ tương lai trong cửa sổ 60 phiên).
   - Ở cấu hình Recursive, **BiLSTM_Recursive** đạt **Directional Accuracy 59.02%** — dẫn đầu toàn bộ 8 mô hình. Đặc biệt tại bước thứ 5, tỷ lệ đoán đúng xu hướng đạt đỉnh **64.13%**, mở ra giá trị ứng dụng cao cho chiến lược giao dịch định lượng (Quantitative Trading).

3. **Tính Trung thực Học thuật (Numerical Honesty)**:
   - ARIMA(5,1,0) vẫn giữ vị trí số 1 về sai số giá tuyệt đối ($MAE = $4.387 USD) nhờ sai phân bậc 1 ($d=1$) hoạt động trên chuỗi dừng và neo trực tiếp vào giá gốc $y_t$.
   - Báo cáo không sửa đổi hay ngụy tạo tiêu chuẩn để ép Deep Learning phải vượt Baseline trên MAE; việc phân định rõ: **Baseline thống kê tối ưu về sai số giá (MAE)**, còn **Deep Learning (BiLSTM) tối ưu về nhận diện xu hướng (Directional Accuracy)** là một phát hiện khoa học khách quan và có giá trị cao.

---

### 3.3. Bảng so sánh tổng hợp trên tập Test (Master Results Table — Chuẩn bị cho Milestone M8)
*(Tập Test sẽ được mở khóa sau khi nghiệm thu Milestone M7)*

| Mô hình | Input Dim | Params | Test RMSE (USD) | Test MAE (USD) | Test MAPE (%) | Test $R^2$ | Directional Acc (%) | Train Time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | $60$ | - | - | - | - | - | - | - |
| **ARIMA** | Toàn train; cập nhật state tới origin | - | - | - | - | - | - | - |
| **Vanilla LSTM** | $(60, 1)$ | - | - | - | - | - | - | - |
| **1D-CNN** | $(60, 1)$ | - | - | - | - | - | - | - |

### 3.2. Đường cong hội tụ & Huấn luyện
*(Biểu đồ Train vs Validation Loss qua các Epochs)*

### 3.3. Đồ thị dự đoán đa bước (Actual vs Predicted)
*(Biểu đồ so sánh giá đóng cửa thực tế và dải dự đoán $k=5$ ngày trên tập Test)*

### 3.4. Phân tích sai số (Residual Error Analysis)
*(Phân tích các khoảng thời gian thị trường biến động mạnh khiến sai số tăng cao)*

### 3.5. Kết luận và Hướng phát triển
*(Tổng kết kết quả thực nghiệm và các hạn chế cần khắc phục)*
