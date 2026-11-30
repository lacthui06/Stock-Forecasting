# StockVision — Software Design Specification

Tài liệu thiết kế kiến trúc và kỹ thuật triển khai hệ thống **StockVision** (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND). Nguồn yêu cầu chuẩn: [DEFINE.md](DEFINE.md).

---

## 1. System Architecture

### 1.1. Phong cách kiến trúc
**Layered Batch & Interactive Architecture (Clean Architecture)** phân tách 6 lớp ($L0 \to L5$) với ranh giới phụ thuộc một chiều:
- Mọi xử lý dữ liệu ($L1$), kiến trúc/huấn luyện ($L2$), suy luận ($L3$) và đánh giá ($L4$) tách biệt hoàn toàn khỏi tầng hiển thị ($L5$: Notebooks, Streamlit Web App, HTML Reports).
- Đảm bảo chống rò rỉ dữ liệu tuyệt đối: mọi phép splitting, scaling và kiểm định dừng được khóa trước khi tiếp xúc Validation/Test.

### 1.2. Các lớp và trách nhiệm
| Lớp | Package / Đường dẫn | Trách nhiệm chính | Phụ thuộc được phép | Phân cấp |
|---|---|---|---|---|
| **L5 Presentation** | `app.py`, `notebooks/`, `report/` | Ứng dụng Web Streamlit 3 Tab, 4 Notebooks, Báo cáo HTML/PDF & Slide PDF 5 phút | `L1–L4`, `outputs/published/` | Core + Ext |
| **L4 Evaluation** | `src/evaluation/` | Tính 5 metrics VND (`metrics.py`), căn chỉnh ngày (`alignment.py`), xuất biểu đồ 200–300 DPI (`plots.py`) | `L0`, CSV/array dự báo (cấm import `L2`) | Core + Ext |
| **L3 Inference** | `src/predict/` | Dự báo đơn bước `H=1`, Direct `H=5,7` & Recursive "4 cũ + 1 mới" (`forecaster.py`), backtest rolling-origin (`backtest.py`) | `L0–L2` | Core + Ext |
| **L2 Modeling & Training** | `src/models/`, `src/training/` | 4 mô hình (`Linear Regression`, `ARIMA(5,1,0)`, `LSTMForecaster`, `CNN1DForecaster`); train `CTR.VN` (`20 epochs`, `Adam`, `HuberLoss`) & lưu checkpoint `.pt/.pkl/.json` | `L0–L1` | Core + Ext |
| **L1 Data** | `src/datasets/` | Thu thập snapshot (`collection.py`), validate (`validation.py`), chronological split (`splitting.py`), EDA (`eda.py`), trích xuất 4 biến $I(0)$ (`features.py`), scaling (`scaling.py`), windowing (`windows.py`) | `L0` | Core |
| **L0 Foundation** | `src/utils/`, `config/` | Đọc/validate cấu hình YAML (`config.py`), logging, atomic I/O, seed cố định, exception hierarchy (`errors.py`) | Không | Core |

### 1.3. Hệ thống ngoài
| Hệ thống ngoài | Vai trò | Giao tiếp | Ghi chú |
|---|---|---|---|
| **Yahoo Finance (`yfinance`)** | Nạp dữ liệu lịch sử 5 năm & đồng bộ phiên mới cho Live Forecast | Thư viện Python (`auto_adjust=False`, `interval=1d`) | Fallback an toàn qua cache CSV `data/raw/CTR.VN.csv` khi offline |
| **Hệ thống File Cục bộ** | Lưu snapshot, checkpoints thật, bảng CSV, biểu đồ & báo cáo | `utils.io` & `Pathlib` | Ghi kiểm soát toàn vẹn SHA256 trong `registry.json` |
| **Streamlit Runtime** | Giao diện Web tương tác cục bộ | `streamlit run app.py` | Tích hợp Plotly Nến Nhật (Candlestick + MA20/MA50) |

### 1.4. Sơ đồ Kiến trúc Tổng thể
```mermaid
flowchart LR
    L0["L0 Foundation<br/>config + utils + seed=42"]
    L1["L1 Data<br/>CTR.VN + Chronological Split + 4 Features I(0)"]
    L2["L2 Modeling & Training<br/>LR + ARIMA(5,1,0) + LSTM(32) + 1D-CNN(32)"]
    L3["L3 Inference<br/>H=1, Direct H=5/7, Recursive '4 cu + 1 moi'"]
    L4["L4 Evaluation<br/>RMSE, MAE, MAPE, R2, DA (VND) + Plots"]
    L5["L5 Presentation<br/>Streamlit (app.py) + 4 Notebooks + HTML/PDF"]

    L0 -.-> L1 & L2 & L3 & L4
    L1 -->|"Windows (B,4,1) / (B,5)"| L2
    L2 -->|"Checkpoints .pt/.pkl/.json"| L3
    L3 -->|"Predictions VND"| L4
    L4 & L3 -->|"CSV + Plots + Registry"| L5
```

### 1.5. Quy tắc phụ thuộc một chiều
`utils ← datasets ← models ← training ← predict`. Tầng `evaluation` độc lập chỉ đọc mảng dự báo/giá gốc và CSV, **không import `models` hay `training`**. Thư mục `tests/` kiểm thử xuyên suốt tất cả các tầng.

### 1.6. Lựa chọn công nghệ
- **PyTorch (CPU)** + **Adam** + **HuberLoss**: Giảm độ nhạy trước các phiên biến động cực đại trần/sàn $\pm 7\%$ trên sàn HOSE.
- **Statsmodels ARIMA(5,1,0)**: Dùng `append(refit=False)` cho dự báo nhân quả nối tiếp trên Holdout Test mà không tái ước lượng tham số tương lai.
- **Scikit-learn**: `LinearRegression`, `StandardScaler`, `MinMaxScaler`.
- **Plotly & Matplotlib/Seaborn**: Nến Nhật tương tác trên Web App và biểu đồ chuẩn công bố trong HTML.

---

## 2. Modules — Thiết kế Module Chức năng

| Thành phần | Tệp tiêu biểu | Chức năng & Trách nhiệm |
|---|---|---|
| **Cấu hình & Tiện ích (`src/utils/`)** | `config.py`, `errors.py`, `io.py`, `logging_utils.py` | Load & validate `config/default_config.yaml`, định nghĩa `ShapeError`, `LeakageError`, `ConfigError` |
| **Dữ liệu & Đặc trưng (`src/datasets/`)** | `collection.py`, `splitting.py`, `eda.py`, `features.py`, `windows.py` | Khóa ranh giới thời gian `lock_split`, kiểm định ADF/KPSS, tạo 4 biến $I(0)$ `build_quantitative_features`, cắt cửa sổ `make_windows` |
| **Kiến trúc Mô hình (`src/models/`)** | `base.py`, `baselines.py`, `lstm.py`, `cnn.py`, `factory.py` | Kiểm tra tensor `validate_input_tensor`, `LinearRegressionBaseline`, `ArimaBaseline`, `LSTMForecaster`, `CNN1DForecaster` |
| **Huấn luyện (`src/training/`)** | `trainer.py`, `tuning.py`, `checkpoint.py` | Hỗ trợ vòng lặp PyTorch, lưu/nạp checkpoint an toàn (thư viện mở rộng Early Stopping / Optuna) |
| **Suy luận (`src/predict/`)** | `forecaster.py`, `backtest.py`, `future.py` | Dự báo Direct, Recursive (`rollout_linear_recursive`, `rollout_torch_logreturn_recursive`) và Backtest |
| **Đánh giá (`src/evaluation/`)** | `metrics.py`, `alignment.py`, `plots.py` | Tính 5 metrics (`calculate_metrics`), đồng bộ cohort, vẽ biểu đồ |
| **Scripts Thực nghiệm (`scripts/`)** | `run_ctr_eda_and_features.py`, `run_pure_h1_experiments.py`, `run_pure_multistep_experiments.py`, `run_recursive_vs_direct.py`, `run_input_ablation.py`, `generate_multistep_heatmaps.py`, `generate_learning_curves.py`, `run_benchmark_resources.py`, `build_full_report_html.py` | Tái lập trọn vẹn EDA, thực nghiệm `H=1, 5, 7`, Expanding/Rolling CV (`TH1/TH2`), Ablation 3 Case, Learning Curves, Heatmaps, Benchmark và dựng HTML |
| **Giao diện Web (`app.py`)** | `app.py` | Giao diện Streamlit 3 Tab đọc trực tiếp `outputs/published/models/registry.json` và `outputs/published/*.csv` |

---

## 3. Folder Structure — Tổ chức Dự án

```text
Stock-Forecasting/
├── app.py                              # Ứng dụng Web tương tác Streamlit (3 Tabs: Live, Backtest, Benchmark)
├── config/
│   └── default_config.yaml             # Cấu hình chuẩn: CTR.VN, L=5, epochs=20, lr=0.005, hidden=32, dropout=0.1
├── data/
│   └── raw/CTR.VN.csv                  # Snapshot 1,238 phiên HOSE (2022-02-23 -> 2026-11-20)
├── docs/                               # Playbook kỹ thuật EDA, Feature Engineering, PyTorch DL
├── notebooks/
│   ├── 01_eda.ipynb                    # EDA CTR.VN, ADF/KPSS, chu kỳ 5 phiên & PACF
│   ├── 02_feature_engineering.ipynb    # Ma trận tương quan, 4 đặc trưng I(0) & Tensor 3D (L=5)
│   ├── 03_modeling.ipynb               # Thực nghiệm H=1 + Expanding/Rolling CV (TH1 vs TH2)
│   └── 04_multi_step_extension.ipynb   # Mở rộng đa bước H=5 và H=7 với L=5
├── outputs/
│   └── published/
│       ├── models/                     # Checkpoints thật (.pt, .pkl, .json) + registry.json
│       ├── eda/                        # Biểu đồ EDA chi tiết
│       ├── plots/                      # Biểu đồ thực nghiệm (Heatmaps H=1/5/7, Learning Curves, Ablation, Benchmark)
│       └── *.csv                       # Toàn bộ bảng số liệu đo đạc thực tế 100%
├── report/
│   ├── index.html                      # Báo cáo kỹ thuật tổng hợp HTML (ưu tiên biểu đồ, bảng collapse)
│   ├── final_submission/                # Báo cáo PDF, nguồn LaTeX và công cụ biên dịch
│   ├── presentation_5min.html          # Slide thuyết trình 5 phút (CTR.VN, DEFINE & DESIGN)
│   └── presentation_5min.pdf           # Bản PDF xuất trực tiếp từ Slide 5 phút
├── scripts/                            # Toàn bộ scripts thực nghiệm, ablation, benchmark & build HTML
├── src/                                # Core package Clean Architecture (kèm README.md từng module)
├── tests/                              # Bộ kiểm thử PyTest tự động (96 test cases)
├── DEFINE.md                           # Đặc tả yêu cầu & phạm vi chuẩn (7 mục)
├── DESIGN.md                           # Thiết kế kỹ thuật chi tiết (7 mục)
├── DESCRIPTION.md                      # Phiếu đăng ký đề tài
├── README.md                           # Tài liệu điều phối & hướng dẫn chạy dự án
└── walkthrough.md                      # Tài liệu sống duy nhất ghi nhật ký & số liệu thực nghiệm
```

---

## 4. Data Flow — Luồng Xử lý Dữ liệu & Thiết kế Thực nghiệm

### 4.1. Sơ đồ Luồng Thực thi
```text
data/raw/CTR.VN.csv (1,238 phiên)
  └─► Chronological Split 70/15/15 (866 Train / 185 Val / 187 Test) + CV Folds (main & rolling)
        ├─► EDA & Correlation Audit (9x9 Heatmap OHLCV + 4 Features I(0)) + PACF (L=5)
        ├─► Windowing L=5 ─► Input Ablation: [1F log_return (B,4,1)] vs [4F I(0) (B,5,4)] vs [Close C (B,5,1)]
        ├─► Train 4 Mô hình (LR, ARIMA(5,1,0), LSTM(32), 1D-CNN(32)) · TH1 Cold vs TH2 Warm
        └─► Inference (Direct H=1,5,7 & Recursive '4 cu + 1 moi') ─► Khôi phục VND ─► Eval / HTML / app.py
```

### 4.2. Bảng Stage Chi tiết
| Stage | Input | Processing | Output Artifact |
|---|---|---|---|
| 1. Collection & Split | `CTR.VN.csv` | Khóa biên ngày tuần tự trước EDA | Train `866` / Val `185` / Test `187` |
| 2. EDA & Feature Audit | Train `Close`, OHLCV | ADF/KPSS, PACF, Heatmap chung 9×9 | `ctr_ohlcv_correlation_heatmap.png`, `ctr_eda_*.png` |
| 3. Input Ablation | 3 Case Đầu vào | Đối chứng `1F log_return` vs `4F I(0)` vs `Close gốc C` | `input_ablation_results.csv`, `ctr_input_ablation_comparison.png` |
| 4. Single & Walk-Forward CV | `L=5` windows | Chạy `H=1, 5, 7` trên `Single`, `Expanding main`, `Rolling 600` (`TH1` & `TH2`) | `outputs/published/models/`, `*_cv_th1_th2_results.csv`, Heatmaps |
| 5. Extensions & Benchmark | Checkpoints thật | `Direct vs Recursive`, `Learning Curves`, `Validation Audit`, `CPU Benchmark` | `multistep_direct_vs_recursive.csv`, `model_benchmark_resources.csv` |
| 6. Presentation | CSV + Plots + Checkpoints | Render `report/index.html`, `presentation_5min.html/.pdf` và phục vụ `app.py` | HTML/PDF + Live Web UI |

### 4.3. Ranh giới Chống Leakage
- Mọi scaler (`MinMaxScaler`, `StandardScaler`, `Z-score`), tham số `ARIMA` và `Linear Regression` chỉ fit trên Train của từng split/fold.
- Khi dự báo phiên Test đầu tiên tại `n_dev`, cửa sổ lookback lấy `L=5` phiên ngay trước `n_dev` (dữ liệu lịch sử đã đóng cửa trước phiên dự báo — hoàn toàn nhân quả).
- Trong dò siêu tham số (`ctr_val_hyperparam_audit.png`), đánh giá chỉ thực hiện trên Validation `[866..1051]`, tuyệt đối không chạm Holdout Test `[1051..1238]`.

### 4.4. Cơ sở Kỹ thuật theo Đặc tính Dữ liệu (`L=5`, `input_dim=1`, 4 Mô hình)
- **Vì sao chọn `1F log_return` (`input_dim=1`)**: `Close` không dừng $I(1)$ khiến mạng học trên `MinMaxScaler` sập xuống `R² = -0.182` ở `H=7` khi gặp vùng giá mới; `OHLC` thô đa cộng tuyến `~1.00`; đưa thêm `4F I(0)` làm tăng nhiễu thanh khoản/spread trên tập train ngắn `866` mẫu (`LSTM H=7 R² = 0.428` vs `0.662` của `1F`).
- **4 Mô hình Đối đầu**:
  - `LinearRegressionBaseline`: `(B, 5)` `Close` chuẩn hóa Z-score $\to$ `Linear(5 → H)` $\to$ Inverse Z-score.
  - `ArimaBaseline`: `ARIMA(5,1,0)` sai phân $d=1$, fit MLE trên Train và `append(refit=False)` trượt tuần tự qua từng phiên.
  - `LSTMForecaster`: `(B, 4, 1)` $\to$ `2x LSTM(hidden=32, dropout=0.1)` $\to$ Last Step `(B, 32)` $\to$ `Linear(32 → H)` $\to$ $P_t \cdot \exp(\hat{r})$.
  - `CNN1DForecaster`: `(B, 4, 1)` $\to$ `Permute(B, 1, 4)` $\to$ `Conv1d(1→32, k=3, pad=1) + BN + ReLU + MaxPool(2)` $\to$ `Conv1d(32→16, k=3, pad=1) + BN + ReLU` $\to$ `AdaptiveAvgPool1d(1) + Dropout(0.1) + Linear(16 → H)` $\to$ $P_t \cdot \exp(\hat{r})$.

---

## 5. Interface / APIs — Hợp đồng Giao tiếp & Kiến trúc UI

### 5.1. Hợp đồng Tensor & Kiến trúc Chạy Thật
- **Deep Learning Input**: `torch.float32`, shape `(Batch, 4, 1)` cho `input_dim=1` (4 bước `log_return` từ `L=5` `Close`), hoặc `(Batch, 5, 4)` cho nhánh đối chứng `4F`.
- **Deep Learning Output**: `(Batch, H)` (`H ∈ {1, 5, 7}`) trên không gian `log_return`, khôi phục VND qua `X[:, -1:] * np.exp(pred_ret)`.
- **Train Hyperparameters**: `Adam(lr=0.005)`, `HuberLoss()`, `epochs=20`, `batch_size=32`, `seed=42` (`TH2 Warm`: Fold 1 `20 ep, lr=0.004`, các bước sau `12 ep, lr=0.002`, `seed=101`).

### 5.2. Kiến trúc Giao diện Web Streamlit (`app.py`)
Khởi chạy qua `streamlit run app.py`:
- **Sidebar**: Mã cố định `CTR.VN (L=5)`, chọn chiến lược (`Single-Split`, `Expanding CV main`, `Rolling CV rolling`, `TH1/TH2`), chân trời `H ∈ {1, 5, 7}`, và chọn mô hình.
- **3 Tab theo đúng thứ tự code thực tế**:
  1. **Tab 1 — Dự báo Phiên Tới (Live Forecast & Candlestick)**: Nạp 5 phiên mới nhất từ `CTR.VN.csv`, nút đồng bộ từ Yahoo Finance, biểu đồ nến Nhật Plotly (`Candlestick + MA20/MA50 + Rangeslider`), tùy chọn What-If sửa 5 giá đầu vào và suy luận bằng checkpoints thật.
  2. **Tab 2 — Kiểm định Lịch sử (Backtest Holdout Test)**: Thanh trượt chọn ngày origin trên 187 phiên Holdout Test, hiển thị nến/đường giá, quỹ đạo `Direct` & `Recursive` và sai số VND từng phiên.
  3. **Tab 3 — Tổng hợp Hiệu năng, Benchmark & EDA**: Toàn bộ bảng metrics CSV, CPU Resource Benchmark, Learning Curves và biểu đồ xuất bản.

### 5.3. Exception Hierarchy & Reproducibility
- `src/utils/errors.py` định nghĩa chuẩn `StockVisionError`, `ConfigError`, `SchemaMismatchError`, `ShapeError`, `LeakageError`, `InsufficientSamplesError`.
- Cố định `torch.manual_seed` và `np.random.seed`, lưu hash SHA256 trong `outputs/published/models/registry.json`.

---

## 6. Milestones & Deliverables

1. **Chặng 1 — Data, EDA & Feature Audit**: Thu thập `CTR.VN.csv` (1,238 phiên), khóa chronological split, ADF/KPSS, PACF ($L=5$), Heatmap chung 9×9 và Đối chứng 3 Case Đầu vào.
2. **Chặng 2 — Modeling & Walk-Forward CV ($H=1, 5, 7$)**: Cài đặt 4 mô hình, chạy `Single-Split`, `Expanding CV (main)` & `Rolling CV (rolling)` với `TH1 Cold` vs `TH2 Warm`, xuất đủ Heatmaps $H \in \{1, 5, 7\}$.
3. **Chặng 3 — Extensions, UI & Verification**: `Direct vs Recursive ("4 cũ + 1 mới")`, `CPU Benchmark`, `Learning Curves`, `Validation Hyperparameter Audit`, `app.py` (3 Tabs), `4 Notebooks`, `report/index.html` (ưu tiên visualize, bảng thu gọn), `presentation_5min.html/.pdf` và `96/96` PyTest passed.

---

## 7. Technical Risks & Audit

| ID | Rủi ro kỹ thuật | Mức độ | Giải pháp đã triển khai |
|---|---|---|---|
| **R-01** | **Out-of-Distribution (OOD) Shift** khi giá cổ phiếu sang vùng mới | Cao | Học trên `log_return` dừng $I(0)$ (`R²=0.662` ở `H=7` thay vì `-0.182` như `Close gốc C`). |
| **R-02** | **Đa cộng tuyến OHLCV thô** ($r \approx 0.998$) & nhiễu đa biến trên tập ngắn | Cao | Chứng minh qua Heatmap 9×9 & Ablation 3 Case: loại O-H-L-V, chốt `input_dim=1`. |
| **R-03** | **Tích tụ sai số đa bước (Recursive Compounding Error)** | Trung bình | Đối chứng rõ `Direct` vs `Recursive ("4 cũ + 1 mới")`: chọn `Direct` cho `H=7`. |
| **R-04** | **Data Leakage** khi chia tập / scale / chọn siêu tham số | Cao | Strict chronological split, train-only fit, dò siêu tham số chỉ trên `Val (866..1051)`. |
| **R-05** | **Lỗi mạng API `yfinance`** khi chạy offline hoặc demo | Trung bình | Cache bất biến `data/raw/CTR.VN.csv`, UI chỉ đọc/tùy chọn sync an toàn. |
| **R-06** | **Kích thước artifact ARIMA lớn (`5.64 MB`)** so với PyTorch (`14–56 KB`) | Thấp | Ghi nhận minh bạch trong CPU Benchmark (`model_benchmark_resources.csv`) để tối ưu phục vụ. |
