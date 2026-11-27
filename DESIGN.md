# StockVision — Software Design Specification

Thiết kế kiến trúc và kỹ thuật triển khai hệ thống `StockVision` tập trung cho mã cổ phiếu Viettel Construction (`CTR.VN`) với cửa sổ cố định $L = 5$ phiên và bộ 4 đặc trưng rút gọn. Nguồn yêu cầu chuẩn: [DEFINE.md](DEFINE.md).

---

## 1. System Architecture

### 1.1. Phong cách kiến trúc
**Layered batch & interactive architecture (Clean Architecture)** phân tách rõ các tầng trách nhiệm:
- `L0 Foundation` (`src/utils/`, `config/default_config.yaml`): Cấu hình, seed cố định (`seed=42`), logging, atomic I/O, provenance, exception hierarchy.
- `L1 Data` (`src/datasets/`): Thu thập snapshot `CTR.VN` (`collection.py`), kiểm tra schema (`validation.py`), phân tách chronological strict split (`splitting.py`), EDA (`eda.py`), trích xuất **4 đặc trưng dừng $I(0)$ rút gọn** (`features.py`: `log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`), scaling train-only (`scaling.py`), đóng gói cửa sổ trượt $L=5$ (`windows.py`).
- `L2 Modeling & Training` (`src/models/`, `src/training/`): Cài đặt chuẩn 4 lớp mô hình (**Linear Regression**, **ARIMA(5,1,0)**, **LSTM**, **1D-CNN**); vòng lặp huấn luyện `CTR.VN` chạy cố định `20 epochs` (`lr=0.005`, `Adam`, `HuberLoss`) cho Cold Start và `20 → 12 epochs` (`lr=0.004 → 0.002`) cho Warm Start, kèm lưu/nạp checkpoint `.pt/.pkl/.json` (thư viện `trainer.py` & `tuning.py` hỗ trợ mở rộng Early Stopping và Optuna).
- `L3 Inference` (`src/predict/`): Điều phối dự báo đơn bước ($H=1$) & đa bước ($H=5, 7$), backtest rolling-origin và dự báo tương lai trên lịch giao dịch.
- `L4 Evaluation` (`src/evaluation/`): Tính toán RMSE (VND), MAE (VND), MAPE (%), $R^2$, Directional Accuracy (%) và sinh hệ thống biểu đồ 300 DPI.
- `L5 Presentation & Interactive UI`:
  - 4 Jupyter Notebooks (`notebooks/01_eda.ipynb` $\to$ `04_multi_step_extension.ipynb`).
  - Ứng dụng Web **Streamlit (`app.py`)** phục vụ Backtest Holdout Test và Live Forecast nạp trực tiếp model checkpoints thật từ `outputs/published/models/`.
  - Báo cáo kỹ thuật HTML (`report/index.html`, `report/walkthrough.html`).

### 1.2. Quy tắc phụ thuộc một chiều
`utils ← datasets ← models ← training ← predict`; tầng `evaluation` độc lập chỉ đọc CSV/array giá gốc; `app.py`, `scripts/` và `notebooks/` gọi qua module `src/` và artifacts xuất bản trong `outputs/published/`.

---

## 2. Cấu trúc Thư mục Dự án

```text
Stock-Forecasting/
├── app.py                              # Ứng dụng Web tương tác Streamlit (CTR.VN, L=5)
├── config/
│   └── default_config.yaml             # Cấu hình chuẩn: ticker=CTR.VN, lookback=5, horizon=5
├── data/
│   └── raw/CTR.VN.csv                  # Snapshot 1,238 phiên HOSE (2022-02-23 -> 2026-11-20)
├── docs/                               # Playbook kỹ thuật EDA, Feature Engineering, DL
├── notebooks/
│   ├── 01_eda.ipynb                    # Phân tích chuỗi CTR.VN, ADF/KPSS, chu kỳ 5 phiên & PACF
│   ├── 02_feature_engineering.ipynb    # Rút gọn 4 đặc trưng I(0), Frozen Scaler, Tensor 3D (L=5)
│   ├── 03_modeling.ipynb               # Thực nghiệm H=1 + Expanding/Rolling CV (TH1 vs TH2)
│   └── 04_multi_step_extension.ipynb   # Mở rộng đa bước H=5 và H=7 với L=5
├── outputs/
│   └── published/
│       ├── models/                     # Checkpoints thật (.pt, .pkl/json) cho app.py
│       ├── eda/                        # Biểu đồ EDA chuẩn trên CTR.VN
│       ├── plots/                      # Biểu đồ thực nghiệm không chồng chữ
│       └── *.csv                       # Bảng số liệu đo đạc thực tế 100%
├── report/
│   ├── index.html                      # Báo cáo kỹ thuật tổng hợp HTML (ưu tiên biểu đồ, bảng collapse)
│   ├── walkthrough.html                # Bản sao đồng bộ báo cáo nghiệm thu
│   ├── presentation_5min.html          # Slide thuyết trình 5 phút (CTR.VN, DEFINE & DESIGN)
│   └── presentation_5min.pdf           # Bản PDF xuất trực tiếp từ Slide 5 phút
├── scripts/                            # Scripts thực nghiệm, build notebook & build HTML
├── src/                                # Core package Clean Architecture
└── tests/                              # Bộ kiểm thử PyTest tự động
```

---

## 3. Thiết kế Dữ liệu, Đặc trưng & Mô hình ($L = 5$)

### 3.1. Bộ 4 Đặc trưng Rút gọn Nhân quả (`src/datasets/features.py`)
Hàm `build_quantitative_features(df, reduced=True)` trả về tensor 4 chiều $(T, 4)$ gồm:
1. `log_return` = $\ln(\text{Close}_t / \text{Close}_{t-1})$
2. `intraday_spread` = $(\text{High}_t - \text{Low}_t) / \text{Close}_t$
3. `volume_ratio` = $\ln(\text{Volume}_t / \text{MA}_{20}(\text{Volume}_t))$
4. `trend_dist_ma20` = $(\text{Close}_t - \text{MA}_{20}(\text{Close}_t)) / \text{MA}_{20}(\text{Close}_t)$

Các đặc trưng dư thừa từ phiên bản trước (`intraday_body`, `rsi_14_norm`, `upper_shadow`) được loại bỏ ở cấu hình mặc định nhằm loại trừ đa cộng tuyến ($r = 0.83$ và $r = 0.86$) và tối ưu hóa cho cửa sổ ngắn $L = 5$.

### 3.2. Hợp đồng Tensor & 4 Mô hình (`L = 5`)
- **Đầu vào DL (Log-Return Sequence)**: Với $L = 5$ phiên giá đóng cửa $[P_{t-4}, P_{t-3}, P_{t-2}, P_{t-1}, P_t]$, chuỗi $4$ bước log-return liên tiếp có shape $(B, 4, 1)$ được đưa vào:
  - `LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, dropout=0.1, horizon=H)`
  - `CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.1, horizon=H)` (`min_lookback=2` nên chiều $L-1=4$ hợp lệ qua `Conv1d(padding=1) -> MaxPool1d(2) -> AdaptiveAvgPool1d(1)`).
- **Khôi phục giá VND**: $\hat{P}_{t+h} = P_t \cdot \exp(\hat{r}_{t+h})$ với $h = 1 \dots H$ ($H \in \{1, 5, 7\}$).
- **LinearRegressionBaseline**: Nhận vector giá $L = 5$ phiên chuẩn hóa $(B, 5)$, xuất dự báo $(B, H)$.
- **ArimaBaseline**: `ARIMA(order=(5,1,0))` fit trên Train và dự báo $H$ bước từ từng cửa sổ quá khứ bằng `apply(refit=False)`.

---

## 4. Kiến trúc Giao diện Web Streamlit (`app.py`)

`app.py` cung cấp giao diện web cục bộ chạy qua lệnh `streamlit run app.py`:
- **Thanh điều khiển bên trái (Sidebar)**:
  - Mã cổ phiếu cố định: `CTR.VN (Viettel Construction - Sàn HOSE, VND)` với thông số `L = 5`.
  - Chọn chiến lược dữ liệu/nhánh CV: `Single-Split 70/15/15`, `Expanding Window CV (main - TH1/TH2)`, `Rolling Window CV (rolling - TH1/TH2)`.
  - Chọn chân trời dự báo $H \in \{1, 5, 7\}$ và chọn một hoặc nhiều mô hình trong bộ 4 mô hình.
- **3 Tab chức năng chính**:
  1. **Dự báo Phiên Tới (Live Forecast & Candlestick)**: Tự động nạp 5 phiên đóng cửa mới nhất từ `data/raw/CTR.VN.csv`, nút cập nhật dữ liệu mới từ Yahoo Finance (`yfinance`), hiển thị biểu đồ nến Nhật Plotly (Candlestick + MA20/MA50 + Rangeslider), cho phép chỉnh sửa thủ công 5 giá đầu vào để kiểm thử giả lập (What-If) và hiển thị bảng/đồ thị dự báo $H$ phiên tới bằng checkpoints thật.
  2. **Backtest Holdout Test**: Thanh trượt chọn ngày origin trong tập Test `CTR.VN`, hiển thị 5 phiên lookback, quỹ đạo dự báo $H$ ngày kế tiếp so với giá thực tế và sai số tuyệt đối VND từng phiên.
  3. **Tổng hợp Hiệu năng, Benchmark & Learning Curves**: Hiển thị bảng đối chiếu metrics thực đo (`Expanding` vs `Rolling`, `TH1` vs `TH2`), so sánh **Direct vs Recursive ("4 cũ + 1 mới")**, **CPU Resource Benchmark** (train/inference latency, RAM, model size), biểu đồ **Learning Curves (Train vs Val Loss)** và các biểu đồ EDA chuẩn hóa.

---

## 5. Thực nghiệm Bổ sung & Chẩn đoán Hệ thống
- **Đối chứng 3 Case Đầu vào** (`scripts/run_input_ablation.py` $\to$ `outputs/published/input_ablation_results.csv`): Thực nghiệm so sánh trực tiếp `1F log_return` vs `4F I(0)` vs `1F Close gốc C (MinMaxScaler)` cho `LSTM` và `1D-CNN` tại $H \in \{1, 5, 7\}$ (`ctr_input_ablation_comparison.png`), kết hợp Ma trận tương quan chung 9×9 (`ctr_ohlcv_correlation_heatmap.png`).
- **Heatmaps Đa bước `H=5, 7` (Expanding & Rolling CV)** (`scripts/generate_multistep_heatmaps.py` $\to$ `multistep_h5_cv_th1_th2_results.csv`, `multistep_h7_cv_th1_th2_results.csv`): Bổ sung Performance Heatmap $R^2$ theo Fold (`Fold 1..3` + `Holdout Test`) và `TH1/TH2` cho đủ cả $H=1, 5, 7$.
- **Kiểm chứng Siêu tham số trên Validation (`866..1051`)**: Khảo sát lưới sạch leakage trên tập Validation (`ctr_val_hyperparam_audit.png`) xác nhận cấu hình mặc định `hidden=32, lr=0.005, 20 epochs` khớp cấu hình tối ưu trên Val.
- **So sánh Direct vs Recursive ("4 cũ + 1 mới")** (`scripts/run_recursive_vs_direct.py` $\to$ `outputs/published/multistep_direct_vs_recursive.csv`): Đối chiếu dự báo trực tiếp (Direct $H=5,7$) với dự báo cuốn chiếu từng bước (Recursive dùng mô hình $H=1$ trên cửa sổ trượt 4 giá cũ + 1 giá mới dự báo).
- **CPU Resource Benchmark** (`scripts/run_benchmark_resources.py` $\to$ `outputs/published/model_benchmark_resources.csv`): Đo lường thời gian huấn luyện, độ trễ suy luận (ms/sample), dung lượng checkpoint và bộ nhớ RAM thực tế trên CPU.
- **Learning Curves (Train vs Validation Loss)** (`scripts/generate_learning_curves.py` $\to$ `outputs/published/learning_curves_history.csv`): Ghi nhận lịch sử Huber Loss qua từng epoch cho `LSTM` và `1D-CNN` ở cả $H=1$ (`h1_learning_curves.png`) và đa bước $H=5, 7$ (`multistep_learning_curves.png`).

---

## 6. Ranh giới Chống Rò rỉ Dữ liệu & Kiểm thử
- Mọi kiểm định dừng ADF/KPSS, tính thống kê và fit mô hình đều khóa ranh giới trước tập Holdout Test (`n_dev = 1051`, Holdout Test `187` phiên `CTR.VN`).
- Kiểm chứng tính toàn vẹn thông qua bộ kiểm thử `pytest tests/ -q` gồm đầy đủ unit test cho config (`CTR.VN`, `L=5`), 4-feature causal extraction, tensor shape contract, anti-leakage windowing và metrics.
