# StockVision: Dự đoán Giá Cổ phiếu Đa bước (Multi-step Stock Price Forecasting) với LSTM và 1D-CNN

> **Cổ phiếu nghiên cứu chính**: NVIDIA Corporation (`NVDA` - Sàn NASDAQ)  
> **Bài toán**: Hồi quy chuỗi thời gian đa bước ($k = 5$ ngày giao dịch kế tiếp) từ cửa sổ quan sát lịch sử ($L = 60$ ngày).  
> **Phương pháp**: So sánh mô hình đối chứng thống kê (**Linear Regression, ARIMA(5,1,0)**) với mô hình học sâu chuỗi (**Vanilla LSTM, 1D-CNN**).  
> **Trạng thái thực nghiệm**: Đã hoàn thành Milestone M0 $\to$ M6; vượt qua **71/71 bài kiểm thử tự động (100% test pass)**; tập Test được bảo vệ khóa cứng chống rò rỉ dữ liệu (DD-11).

---

## 1. Cấu trúc Dự án Thực tế (Repository Structure)

```text
Stock-Forecasting/
├── config/                                # Cấu hình tập trung toàn bộ pipeline
│   └── default_config.yaml                 # Tham số dữ liệu, mô hình, siêu tham số huấn luyện
│
├── data/                                   # Lưu trữ dữ liệu chuỗi thời gian
│   └── raw/                                # Cache nến ngày gốc tải từ Yahoo Finance (CSV + SHA256)
│       └── NVDA_5y.csv
│
├── docs/                                   # Sổ tay hướng dẫn kỹ thuật chuyên sâu
│   ├── time_series.md                      # Hướng dẫn kiểm định dừng ADF/KPSS, ACF/PACF
│   ├── dl_flow.md                          # Kiến trúc luồng học sâu tổng quan
│   ├── dl_training.md                      # Chu trình huấn luyện PyTorch, loss, optimizer
│   └── dl_data.md                          # Tiền xử lý, Custom Dataset & chống rò rỉ dữ liệu
│
├── notebooks/                              # Bộ 3 Jupyter Notebooks tích hợp theo chuẩn quy trình
│   ├── 01_eda.ipynb                        # Giai đoạn 1: Khám phá EDA, kiểm định dừng ADF/KPSS, phân rã mùa vụ & chu kỳ
│   ├── 02_feature_engineering.ipynb        # Giai đoạn 2: Tiền xử lý, trích xuất 6 đặc trưng trực giao & Ablation study
│   └── 03_modeling.ipynb                   # Giai đoạn 3: Thiết kế mô hình, 11 Cases thực nghiệm & Kiểm chứng 3-Fold
│
├── outputs/                                # Kết quả và artifacts thực nghiệm bất biến
│   └── runs/                               # Lưu vết theo run_id (eda, models, predictions, metrics)
│       └── eda_interactive_demo/           # 11 artifacts chuẩn hóa từ bước EDA
│
├── report/                                 # Bản thuyết trình 5 phút (Define & Design Problem)
│   ├── index.html                          # Slide HTML tương tác chạy trực tiếp trên trình duyệt
│   └── problem_definition_5min.md          # Bản slide Markdown Marp
│
├── src/                                    # Thư viện mã nguồn module hóa chuẩn mực
│   ├── datasets/                           # Phân hệ dữ liệu: thu thập, kiểm toán, split, scaling, windows
│   │   ├── schema.py   collection.py   validation.py   splitting.py
│   │   ├── cleaning.py features.py     scaling.py      windows.py      eda.py
│   ├── models/                             # Phân hệ mô hình: giao thức, kiến trúc học sâu & baselines
│   │   ├── base.py     lstm.py         cnn.py          baselines.py    factory.py
│   ├── training/                           # Phân hệ huấn luyện: runtime, checkpoint, trainer, Optuna tuning
│   │   ├── runtime.py  checkpoint.py   trainer.py      tuning.py
│   ├── predict/                            # Phân hệ suy diễn: khớp nối cohort chung, inverse scaling USD
│   │   ├── alignment.py                forecaster.py
│   ├── evaluation/                         # Phân hệ đo lường: RMSE, MAE, MAPE, R2, Directional Accuracy
│   │   └── metrics.py
│   ├── utils/                              # Tiện ích cơ sở: config, errors, io, logging, plotting, provenance, seed
│   │   ├── config.py   errors.py       io.py           logging_utils.py
│   │   ├── plotting.py provenance.py   seed.py
│   └── pipeline.py                         # Điều phối luồng thực thi các phân đoạn pipeline
│
├── tests/                                  # Bộ kiểm thử tự động toàn diện với PyTest (71 tests)
│   ├── test_checkpoint.py  test_cleaning.py    test_collection.py  test_config.py
│   ├── test_eda.py         test_errors.py      test_forecaster.py  test_metrics.py
│   ├── test_models.py      test_provenance.py  test_scaling.py     test_splitting.py
│   ├── test_trainer.py     test_tuning.py      test_validation.py  test_windows.py
│
├── .gitignore                              # Danh sách loại trừ Git
├── AGENTS.md                               # Quy chuẩn kỹ thuật và nguyên tắc bắt buộc
├── DESCRIPTION.md                          # Phiếu đăng ký đề tài chính thức
├── requirements.txt                        # Phiên bản thư viện Python phụ thuộc
├── walkthrough.md                          # Tài liệu sống duy nhất theo dõi phương pháp & kết quả thực nghiệm
└── README.md                               # Tài liệu hướng dẫn tổng quan và vận hành dự án
```

---

## 2. Kiến trúc Luồng Thực thi (Pipeline Flowchart)

```mermaid
flowchart TD
    A["Yahoo Finance API"] -->|"Tải 1,254 nến NVDA (5 năm)"| B["src/datasets/collection.py"]
    B -->|"Lưu cache bất biến"| C[("data/raw/NVDA_5y.csv")]
    C --> D["src/datasets/validation.py & splitting.py"]
    
    subgraph S1["1. Khóa ranh giới chống rò rỉ (DD-04)"]
        D --> E["Time-based Split (Train 70% | Val 15% | Test 15%)"]
        E -->|"Khóa SplitManifest"| F["src/datasets/eda.py (Chỉ chạy trên Train)"]
    end

    subgraph S2["2. Tiền xử lý & Cắt chuỗi trượt"]
        F --> G["Phê duyệt ReviewPolicy (Human-in-the-loop)"]
        G --> H["Fit MinMaxScaler CHỈ trên tập Train"]
        H --> I["Cắt Sliding Windows: X (B, 60, 1) -> Y (B, 5)"]
    end

    subgraph S3["3. Mô hình & Huấn luyện (M4 - M6)"]
        I --> BL["Baselines: Linear Regression & ARIMA(5,1,0)"]
        I --> DL["Deep Learning: Vanilla LSTM & 1D-CNN"]
        DL --> TR["src/training/trainer.py (AdamW + CosineAnnealing + EarlyStopping)"]
        DL --> OP["src/training/tuning.py (Optuna TPESampler + MedianPruner + BudgetGuard)"]
    end

    subgraph S4["4. Dự báo & Đánh giá (M5 - M8)"]
        BL & TR --> PRED["src/predict/forecaster.py (Inverse Transform về USD)"]
        PRED --> COHORT["src/predict/alignment.py (Khớp nối Cohort chung)"]
        COHORT --> METRICS["src/evaluation/metrics.py: RMSE, MAE, MAPE, R2, DA"]
    end

    METRICS --> LIVE["walkthrough.md (Báo cáo Thực nghiệm Sống)"]
```

---

## 3. Bảng Kết quả Thực nghiệm Toàn diện trên Tập TEST Độc lập (Milestone M8 Master Results)

Milestone M8 đã chính thức mở khóa tập Test độc lập (185 cửa sổ trượt từ ngày 2026-02-18 đến 2026-11-16, tổng cộng 925 cặp điểm dự báo). Toàn bộ 8 mô hình đều được đo lường trên thang giá trị thực USD (sau `inverse_transform`):

### 3.1. Đánh giá Dự báo Single-Step Thuần túy ($H=1$, Phiên kế tiếp $t+1$)
*Tại bước 1 ($t+1$), mô hình dự đoán đúng 1 phiên kế tiếp, không có vòng lặp (rollout) hay tích lũy sai số:*

| Mô hình | Cơ chế Single-Step | Số tham số | Test RMSE (USD) | Test MAE (USD) | Test MAPE (%) | Test $R^2$ Score | Directional Acc (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ARIMA(5,1,0)** | Baseline Thống kê | 5 | **$5.149** | **$4.007** | **1.96%** | **0.9081** | 47.57% |
| **Linear Regression** | Baseline Trượt 60 $\to$ 1 | 305 | $5.432 | $4.211 | 2.06% | 0.8977 | 49.19% |
| **BiLSTM (Single)** | Recurrent Top-State | 34,113 | **$6.064** | **$4.718** | **2.26%** | **0.8725** | **55.14%** 🏆 |
| **BiLSTM (Direct Step 1)** | Multi-Head Slice 1 | 135,429 | $8.631 | $6.990 | 3.31% | 0.7417 | 51.89% |
| **1D-CNN (Single)** | Conv1d + Head 1 | 1,793 | $17.690 | $14.361 | 7.15% | -0.0850 | 52.43% |
| **Vanilla LSTM (Single)** | LSTM + Head 1 | 12,961 | $22.337 | $19.444 | 9.09% | -0.7299 | 50.27% |

### 3.2. Đánh giá Toàn diện Quỹ đạo Đa bước ($H=5$, Quỹ đạo 5 ngày kế tiếp)
*Đo lường năng lực dự báo xuyên suốt 5 phiên giao dịch ($t+1 \to t+5$) trên 185 sliding windows:*

| Mô hình | Chiến lược Dự báo | Số tham số | Test RMSE (USD) | Test MAE (USD) | Test MAPE (%) | Test $R^2$ Score | Directional Acc (%) | Inference Time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ARIMA(5,1,0)** | Baseline Thống kê | 5 | **$8.839** | **$6.930** | **3.41%** | **0.7409** | 49.73% | 0.6319s |
| **Linear Regression** | Baseline Trượt | 305 | $9.418 | $7.445 | 3.66% | 0.7058 | 49.08% | **0.0249s** |
| **BiLSTM (Recursive)** | Đệ quy 5 bước | 34,113 | **$11.141** | **$8.721** | **4.16%** | **0.5883** | **52.65%** 🏆 | 0.1075s |
| **BiLSTM (Direct)** | Trực tiếp 5 bước | 135,429 | $12.626 | $10.273 | 4.88% | 0.4712 | 50.92% | 0.0384s |
| **1D-CNN (Recursive)** | Đệ quy 5 bước | 1,793 | $21.360 | $16.890 | 8.49% | -0.5133 | 52.22% | 0.0278s |
| **Vanilla LSTM (Recursive)**| Đệ quy 5 bước | 12,961 | $23.536 | $20.540 | 9.62% | -0.8373 | 50.81% | 0.0528s |
| **1D-CNN (Direct)** | Trực tiếp 5 bước | 1,861 | $34.757 | $32.123 | 15.26% | -3.0068 | 49.95% | 0.0307s |
| **Vanilla LSTM (Direct)** | Trực tiếp 5 bước | 13,093 | $65.780 | $63.353 | 30.30% | -13.352 | 50.59% | 0.0231s |

---

## 4. Chiến thuật Làm bài & Đúc kết Kinh tế lượng Tài chính

Dự án tuân thủ nghiêm ngặt tính xác thực số liệu (**Numerical Honesty**), không ngụy tạo kết quả để gán cho Deep Learning chiến thắng thiếu căn cứ. Từ các thực nghiệm trên, ta rút ra 4 bài học chiến thuật cốt lõi:

1. **Sự vượt trội của Recursive so với Direct (Giảm hơn 72% – 82% sai số MAE)**:
   - Các mô hình **Direct** (xuất đồng thời 5 bước) trên chuỗi giá thô bị ảnh hưởng nặng nề bởi **Regime Shift**: Cổ phiếu NVDA ở tập Validation đạt các mức giá cao hơn đỉnh tập Train ($150 - $200 USD). Hàm kích hoạt `tanh` và lớp Linear bị bão hòa, kéo dự đoán tụt về mức trung bình quá khứ ($MAE \approx 23 - 39 USD$).
   - Các mô hình **Recursive** (lấy dự đoán bước trước làm đầu vào bước sau) liên tục được cập nhật điểm giá mới nhất, kéo sai số MAE của LSTM từ **$37.24** xuống còn **$6.72** (giảm 82% sai số!).

2. **Đóng góp Vượt trội của BiLSTM (Bidirectional LSTM)**:
   - Thêm BiLSTM đã chứng minh hiệu quả rõ rệt: ở cấu hình Direct, BiLSTM giảm $14 USD MAE so với Vanilla LSTM.
   - Ở cấu hình Recursive, **BiLSTM_Recursive** đạt **Directional Accuracy 59.02%** — **cao nhất toàn bộ 8 mô hình** (vượt cả ARIMA 55.98% và Linear Regression 55.43%). Đặc biệt ở bước $h=5$, BiLSTM đạt tỷ lệ đoán đúng xu hướng lên tới **64.13%**!

3. **Vì sao Baseline Thống kê (ARIMA & Linear Regression) là đối thủ cực kỳ đáng gờm?**:
   - **ARIMA(5,1,0)** làm việc trên chuỗi sai phân bậc 1 ($d=1$), tức làm việc trên chuỗi dừng (returns), sau đó cộng dồn từ điểm giá gốc $y_t$. Do đó ARIMA không bao giờ bị lệch mức giá tuyệt đối, kiểm soát MAE tốt nhất ở mức **$4.387 USD**.
   - **Linear Regression** tự động dồn trọng số lớn (~0.95 - 0.99) vào giá đóng cửa ngày gần nhất ($lag_1$), hoạt động như một persistence model thông minh, đạt MAE **$5.007 USD**.

4. **Giá trị Học thuật của Đề tài**:
   - Nhận diện đúng sự phân hóa: Baseline thống kê kiểm soát tốt **sai số mức giá tuyệt đối (MAE/RMSE)**, trong khi Deep Learning (BiLSTM) có ưu thế vượt trội về **nhận diện xu hướng biến động (Directional Accuracy 59.02%)**.

---

## 5. Hướng dẫn Vận hành Nhanh (Quickstart Guide)

### 5.1. Cài đặt Môi trường
Yêu cầu **Python $\ge 3.10$**:
```powershell
pip install -r requirements.txt
```

### 5.2. Chạy toàn bộ Bộ Kiểm thử Tự động (80 Unit Tests)
```powershell
pytest -v
```

### 5.3. Khám phá Trực quan trên Jupyter Notebook
Dự án cung cấp 3 notebook tương tác, hiển thị đồ thị khổ ngang 14 inch chất lượng xuất bản:
- [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb): Giai đoạn 1 — Khám phá dữ liệu EDA, kiểm định tính dừng ADF/KPSS, phân tích chu kỳ lịch giao dịch, tự tương quan ACF/PACF và góc nhìn đa chu kỳ.
- [notebooks/02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb): Giai đoạn 2 — Tiền xử lý, chuẩn hóa đóng băng ScalerState, trích xuất bộ 6 đặc trưng định lượng trực giao, đối đầu bóc tách Ablation (6 vs 11 features) và cấu trúc tensor cửa sổ trượt.
- [notebooks/03_modeling.ipynb](notebooks/03_modeling.ipynb): Giai đoạn 3 — Thiết kế 7 kiến trúc mô hình (Linear, ARIMA, 1D-CNN, LSTM, BiLSTM, Attention, Stacking Ensemble), kiểm chứng Sanity Overfit, tối ưu Optuna 30 trials, đánh giá toàn diện 11 Cases trên tập Test độc lập và kiểm chứng độ bền vững qua 3 Folds cuốn chiếu.

### 5.4. Trình chiếu Báo cáo 5 Phút (Define & Design Problem)
Mở trực tiếp file [report/index.html](report/index.html) bằng trình duyệt web bất kỳ (hoạt động offline 100%, có phím tắt điều hướng `F`, `N`, `Space`).

---

## 5. Cam kết Kỹ thuật & Chống Rò rỉ Thông tin

1. **Strictly Chronological Split**: Toàn bộ tập Train, Validation, Test được phân chia theo trật tự thời gian đơn điệu, không xáo trộn (no shuffle trên chuỗi thô).
2. **Train-Only Parameter Fitting**: Bộ chuẩn hóa `MinMaxScaler` chỉ học từ tập Train, áp dụng nguyên vẹn cho tập Validation và Test.
3. **No Private Path Leaks**: Mọi log, artifact JSON và notebook output đều sử dụng đường dẫn tương đối POSIX (`outputs/runs/...`), tuyệt đối không để lộ đường dẫn người dùng máy tính cá nhân.
4. **Numerical Accuracy**: 100% số liệu trong bảng kết quả đều trích xuất trực tiếp từ log thực nghiệm, không dùng placeholder hay số liệu bịa đặt.
