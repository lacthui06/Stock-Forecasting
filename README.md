# StockVision: Dự đoán Giá Cổ phiếu Đa bước (Multi-step Stock Price Forecasting) với LSTM và 1D-CNN

> **Cổ phiếu nghiên cứu chính**: NVIDIA Corporation (`NVDA` - Sàn NASDAQ)  
> **Bài toán**: Hồi quy chuỗi thời gian đa bước ($k = 5$ ngày giao dịch kế tiếp) từ cửa sổ quan sát lịch sử ($L = 60$ ngày).  
> **Phương pháp**: So sánh mô hình đối chứng thống kê (**Linear Regression, ARIMA(5,1,0)**) với mô hình học sâu chuỗi (**Vanilla LSTM, 1D-CNN**).  
> **Trạng thái thực nghiệm**: Đã hoàn thành Milestone M0 $\to$ M6; vượt qua **71/71 bài kiểm thử tự động (100% test pass)**; tập Test được bảo vệ khóa cứng chống rò rỉ dữ liệu (DD-11).

---

## 1. Cấu trúc Dự án Thực tế (Repository Structure)

```text
Stock-Forecasting/
├── configs/                                # Cấu hình tập trung toàn bộ pipeline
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
├── notebooks/                              # Jupyter Notebooks trực quan hóa khổ ngang
│   ├── 01_eda.ipynb                        # EDA, kiểm định dừng, tương quan chuỗi & cắt cửa sổ trượt
│   └── 02_baselines_and_models.ipynb       # Đánh giá đối chứng Baselines & kiến trúc mô hình học sâu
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

## 3. Bảng Kết quả Thực nghiệm Toàn diện Đa bước trên Tập Validation (Milestone M7)

Theo nguyên tắc **DD-11**, tập Test được khóa hoàn toàn trước giai đoạn nghiệm thu cuối cùng (M8). Dưới đây là kết quả thực tế đo lường trên cùng một cohort 184 cửa sổ trượt của tập Validation (thang giá trị thực USD sau inverse-scaling):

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
- [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb): Phân tích khám phá dữ liệu, kiểm định ADF/KPSS, ACF/PACF, và trực quan hóa phân vùng dữ liệu không rò rỉ.
- [notebooks/02_baselines_and_models.ipynb](notebooks/02_baselines_and_models.ipynb): Khám phá cấu trúc LSTM/CNN, chạy thực nghiệm Baseline Linear Regression & ARIMA, xem bảng metrics 5 bước và đồ thị dự báo.
- [notebooks/03_multistep_and_tuning.ipynb](notebooks/03_multistep_and_tuning.ipynb): So sánh Direct vs Recursive, tối ưu hóa Optuna 6 studies, khảo sát BiLSTM, nhúng 6 biểu đồ toàn khổ ngang 14 inch và phân tích chiến thuật làm bài.

### 5.4. Trình chiếu Báo cáo 5 Phút (Define & Design Problem)
Mở trực tiếp file [report/index.html](report/index.html) bằng trình duyệt web bất kỳ (hoạt động offline 100%, có phím tắt điều hướng `F`, `N`, `Space`).

---

## 5. Cam kết Kỹ thuật & Chống Rò rỉ Thông tin

1. **Strictly Chronological Split**: Toàn bộ tập Train, Validation, Test được phân chia theo trật tự thời gian đơn điệu, không xáo trộn (no shuffle trên chuỗi thô).
2. **Train-Only Parameter Fitting**: Bộ chuẩn hóa `MinMaxScaler` chỉ học từ tập Train, áp dụng nguyên vẹn cho tập Validation và Test.
3. **No Private Path Leaks**: Mọi log, artifact JSON và notebook output đều sử dụng đường dẫn tương đối POSIX (`outputs/runs/...`), tuyệt đối không để lộ đường dẫn người dùng máy tính cá nhân.
4. **Numerical Accuracy**: 100% số liệu trong bảng kết quả đều trích xuất trực tiếp từ log thực nghiệm, không dùng placeholder hay số liệu bịa đặt.
