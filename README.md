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

## 3. Ngưỡng Đối chứng Thực nghiệm Thực tế trên Tập Validation (Baseline Benchmarking)

Theo nguyên tắc **DD-11**, tập Test được khóa hoàn toàn trước giai đoạn nghiệm thu cuối cùng (M8). Dưới đây là kết quả thực tế trên 184 cửa sổ trượt của tập Validation (thang giá trị thực USD):

| Mô hình Đối chứng | Val RMSE (USD) | Val MAE (USD) | Val MAPE (%) | Val $R^2$ Score | Directional Acc (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Regression Baseline** | $6.529 | $5.007 | 2.86% | 0.8369 | 55.43% |
| **ARIMA(5,1,0) Baseline** | **$5.920** | **$4.387** | **2.47%** | **0.8659** | **55.98%** |

*Ghi chú*: Cả hai mô hình đạt $R^2 > 0.83$, thiết lập mức sàn chuẩn xác cao để so sánh hiệu năng các mạng học sâu (LSTM, 1D-CNN).

---

## 4. Hướng dẫn Vận hành Nhanh (Quickstart Guide)

### 4.1. Cài đặt Môi trường
Yêu cầu **Python $\ge 3.10$**:
```powershell
pip install -r requirements.txt
```

### 4.2. Chạy toàn bộ Bộ Kiểm thử Tự động (71 Unit Tests)
```powershell
pytest -v
```

### 4.3. Khám phá Trực quan trên Jupyter Notebook
Dự án cung cấp 2 notebook tương tác, hiển thị đồ thị khổ ngang 14 inch chất lượng xuất bản:
- [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb): Phân tích khám phá dữ liệu, kiểm định ADF/KPSS, ACF/PACF, và trực quan hóa phân vùng dữ liệu không rò rỉ.
- [notebooks/02_baselines_and_models.ipynb](notebooks/02_baselines_and_models.ipynb): Khám phá cấu trúc LSTM/CNN, chạy thực nghiệm Baseline Linear Regression & ARIMA, xem bảng metrics 5 bước và đồ thị dự báo.

### 4.4. Trình chiếu Báo cáo 5 Phút (Define & Design Problem)
Mở trực tiếp file [report/index.html](report/index.html) bằng trình duyệt web bất kỳ (hoạt động offline 100%, có phím tắt điều hướng `F`, `N`, `Space`).

---

## 5. Cam kết Kỹ thuật & Chống Rò rỉ Thông tin

1. **Strictly Chronological Split**: Toàn bộ tập Train, Validation, Test được phân chia theo trật tự thời gian đơn điệu, không xáo trộn (no shuffle trên chuỗi thô).
2. **Train-Only Parameter Fitting**: Bộ chuẩn hóa `MinMaxScaler` chỉ học từ tập Train, áp dụng nguyên vẹn cho tập Validation và Test.
3. **No Private Path Leaks**: Mọi log, artifact JSON và notebook output đều sử dụng đường dẫn tương đối POSIX (`outputs/runs/...`), tuyệt đối không để lộ đường dẫn người dùng máy tính cá nhân.
4. **Numerical Accuracy**: 100% số liệu trong bảng kết quả đều trích xuất trực tiếp từ log thực nghiệm, không dùng placeholder hay số liệu bịa đặt.
