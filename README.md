# StockVision — Dự báo Giá Cổ phiếu Đa bước (`CTR.VN`) với LSTM, 1D-CNN & Streamlit

## 1. Thông tin chung & Bối cảnh Dự án

- **Cổ phiếu nghiên cứu duy nhất:** Tổng Công ty CP Công trình Viettel (`CTR.VN` — Sàn HOSE, đơn vị VND, biên độ trần/sàn $\pm 7\%$, `1,238` phiên từ `2022-02-23` đến `2026-11-20`).
- **Bài toán & Cấu hình:** Lookback cố định **`L = 5` phiên (1 tuần giao dịch)** $\to$ Chân trời **`H ∈ {1, 5, 7}` phiên**.
- **4 Mô hình đối đầu:** `Linear Regression`, `ARIMA(5,1,0)`, `LSTM (32×2, dropout=0.1)`, `1D-CNN (C=32, k=3, dropout=0.1)`.
- **Hệ thống thực nghiệm đối xứng:** **3 Case Đầu vào** (`1F log_return` vs `4F I(0)` vs `1F Close gốc C`) $\times$ **2 Chiến lược** (`TH1 Cold Start` vs `TH2 Warm Start`) $\times$ **2 Nhánh Cross-Validation** (`main` Expanding CV vs `rolling` Fixed 600 CV), bên cạnh `Single-Split 70/15/15` (`866 / 185 / 187`).
- **Tài liệu chuẩn hóa:** [DEFINE.md](DEFINE.md) · [DESIGN.md](DESIGN.md) · [DESCRIPTION.md](DESCRIPTION.md) · [src/README.md](src/README.md) · [walkthrough.md](walkthrough.md).

---

## 2. Cấu trúc Thư mục & Vai trò từng Thành phần

```text
Stock-Forecasting/
├── app.py                              # Giao diện Web Streamlit 3 Tab (Live + Candlestick, Backtest, Benchmark)
├── config/
│   └── default_config.yaml             # Cấu hình chuẩn: CTR.VN, L=5, epochs=20, lr=0.005, hidden=32, dropout=0.1
├── data/
│   └── raw/CTR.VN.csv                  # Snapshot bất biến 1,238 phiên HOSE (VND)
├── notebooks/
│   ├── 01_eda.ipynb                    # EDA CTR.VN, kiểm định ADF/KPSS, chu kỳ 5 phiên & PACF
│   ├── 02_feature_engineering.ipynb    # Ma trận tương quan 9×9, 4 đặc trưng I(0) & Tensor 3D (L=5)
│   ├── 03_modeling.ipynb               # Đơn bước H=1 + Expanding / Rolling CV (TH1 vs TH2)
│   └── 04_multi_step_extension.ipynb   # Đa bước H=5 và H=7 trên L=5, lan truyền sai số h=1..7
├── outputs/published/
│   ├── models/                         # Checkpoints thật (.pt, .pkl, .json) + registry.json
│   ├── eda/                            # Biểu đồ EDA chuẩn Train-only
│   ├── plots/                          # Biểu đồ thực nghiệm (Heatmaps H=1/5/7, Learning Curves, Ablation, Benchmark)
│   └── *.csv                           # Toàn bộ bảng số liệu đo đạc thực tế 100%
├── report/
│   ├── index.html                      # Báo cáo kỹ thuật HTML (ưu tiên biểu đồ, bảng thu gọn)
│   ├── final_submission/
│   │   └── report.pdf                  # Báo cáo PDF theo mẫu report_template
│   ├── presentation_5min.html          # Slide thuyết trình 5 phút (CTR.VN, DEFINE & DESIGN)
│   └── presentation_5min.pdf           # Bản PDF xuất trực tiếp từ Slide 5 phút
├── scripts/                            # Pipeline tái lập thực nghiệm, ablation, heatmaps, benchmark & HTML
├── src/                                # Core package Clean Architecture L0–L5 (xem src/README.md)
└── tests/                              # Bộ kiểm thử tự động PyTest (96 test cases)
```

---

## 3. Luồng Thực thi & Cơ chế Hoạt động (`Pipeline`)

```text
data/raw/CTR.VN.csv (1,238 phiên)
  │  (src/datasets: strict chronological split 70/15/15 · no shuffle)
  ▼
Train (866) / Val (185) / Holdout Test (187)  +  Expanding CV (main) & Rolling CV (rolling)
  │  (EDA Train-only: ADF/KPSS, PACF L=5, Heatmap chung 9×9 OHLCV + 4 Features I(0))
  ▼
Đối chứng 3 Case Đầu vào: [1F log_return (B,4,1)] vs [4F I(0) (B,5,4)] vs [Close gốc C (B,5,1)]
  │  (Huấn luyện 4 mô hình: LR, ARIMA(5,1,0), LSTM(32), 1D-CNN(32) · Adam + HuberLoss, 20 epochs)
  ▼
Suy luận Direct (H=1,5,7) & Recursive ("4 cũ + 1 mới") ─► Khôi phục VND ─► Eval & Checkpoints
  │
  ├─► app.py (Streamlit 3 Tabs: Live + Candlestick / Backtest / Benchmark)
  └─► walkthrough.md + report/index.html + report/final_submission/report.pdf + slides
```

---

## 4. Tóm tắt Kết quả Thực nghiệm Nổi bật (`CTR.VN`, `L = 5`, VND)

### 4.1. Đơn bước (`H = 1`) & Đa bước (`H = 5, 7`) — Holdout Test (`187` phiên)
| Chân Trời | Mô Hình | RMSE (VND) | MAE (VND) | MAPE (%) | $R^2$ Score | Directional Acc (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **H=1** | **Linear Regression** | **1,204.71** | 855.73 | 1.18% | **0.928** | 41.71% |
| **H=1** | **ARIMA(5,1,0)** | 1,212.08 | **854.10** | **1.18%** | 0.927 | 40.64% |
| **H=1** | **LSTM** | 1,220.12 | 880.15 | 1.21% | 0.926 | **48.66%** |
| **H=1** | **1D-CNN** | 1,270.22 | 945.42 | 1.31% | 0.920 | 34.22% |
| **H=5** | **Linear Regression** | 2,114.38 | 1,558.24 | 2.15% | 0.751 | 39.78% |
| **H=5** | **ARIMA(5,1,0)** | **2,099.07** | **1,531.34** | **2.11%** | **0.755** | 45.14% |
| **H=5** | **LSTM** | 2,107.00 | 1,535.37 | 2.11% | 0.753 | **49.62%** |
| **H=5** | **1D-CNN** | 2,147.19 | 1,599.21 | 2.20% | 0.743 | 44.37% |
| **H=7** | **Linear Regression** | 2,429.85 | 1,768.22 | 2.44% | 0.655 | 39.86% |
| **H=7** | **ARIMA(5,1,0)** | 2,411.39 | 1,736.70 | 2.39% | 0.660 | 45.15% |
| **H=7** | **LSTM** | **2,393.25** | **1,707.14** | **2.34%** | **0.665** | 53.43% |
| **H=7** | **1D-CNN** | 2,439.72 | 1,737.54 | 2.38% | 0.652 | **53.67%** |

### 4.2. Các Phát hiện Bổ sung
- **3 Case Đầu vào (`input_ablation_results.csv`)**: `1F log_return (input_dim=1)` giữ ổn định cao nhất (`LSTM H=5 R²=0.757`, `H=7 R²=0.662`); dùng `4F I(0)` bị nhiễu ở chân trời xa (`LSTM H=7 R²=0.428`); dùng `Close gốc C` (`MinMaxScaler`) sập xuống `R² = -0.182` do OOD Shift.
- **TH2 Warm Start (`Rolling CV`)**: Kế thừa `state_dict` qua từng Fold giúp `LSTM` giảm Holdout MAE `-11.5%` (`1,003.28 → 887.94 VND`, `R²=0.925`) và `1D-CNN` giảm `-8.5%` (`987.34 → 903.70 VND`, `R²=0.924`).
- **Direct vs. Recursive ("4 cũ + 1 mới")**: Tại `H=5`, `LSTM Recursive` đạt `MAE = 1,527.14 VND`, `DA = 57.16%`; tại `H=7`, `LSTM Direct` đứng số 1 toàn diện (`R²=0.665`) và nhanh hơn `5–7x`.
- **CPU Latency (`B=1, L=5`)**: `1D-CNN` (`0.120–0.197 ms`), `LSTM` (`0.198–0.319 ms`, file chỉ `55.9 KB`), nhanh hơn `ARIMA(5,1,0)` (`2.24–2.65 ms`, file `5.64 MB`).

Chi tiết biểu đồ và số liệu xem tại [report/index.html](report/index.html), [walkthrough.md](walkthrough.md) và [báo cáo PDF](report/final_submission/report.pdf).

---

## 5. Hướng dẫn Cài đặt, Kiểm thử & Tái lập

### 5.1. Cài đặt & Khởi chạy Web App (`app.py`)
```powershell
pip install -r requirements.txt
streamlit run app.py
```
- **Tab 1 — Live Forecast & Nến Nhật**: Tự động đồng bộ `CTR.VN` từ Yahoo Finance, hiển thị Candlestick + MA20/MA50 + Rangeslider, giả lập What-If 5 phiên và suy luận từ checkpoints thật.
- **Tab 2 — Backtest Holdout Test**: Chọn nhánh CV, chân trời `H ∈ {1, 5, 7}`, `Direct`/`Recursive`, trượt trên `187` phiên Holdout Test.
- **Tab 3 — Benchmark, Learning Curves & EDA**: Duyệt toàn bộ bảng metrics, CPU Benchmark và đồ thị xuất bản.

### 5.2. Kiểm thử Tự động & Tái lập Toàn bộ Pipeline
```powershell
# 1. Bộ kiểm thử PyTest (96/96 test cases)
pytest tests/ -q

# 2. Tái lập thực nghiệm, biểu đồ & HTML Reports
python scripts/run_ctr_eda_and_features.py
python scripts/run_pure_h1_experiments.py
python scripts/run_pure_multistep_experiments.py
python scripts/run_recursive_vs_direct.py
python scripts/run_input_ablation.py
python scripts/generate_learning_curves.py
python scripts/generate_multistep_heatmaps.py
python scripts/run_benchmark_resources.py
python scripts/build_all_4_notebooks.py --branch main
python scripts/build_full_report_html.py
```

---

## 6. Nguyên tắc Kỹ thuật (Anti-Leakage & Numerical Honesty)

1. **Chronological Split (`No Shuffle`)**: Phân chia tuyệt đối theo thời gian, không xáo trộn chuỗi hay nội suy bằng thông tin tương lai.
2. **Train-Only Fitting & Clean Validation**: Mọi tham số chuẩn hóa, ước lượng ARIMA/OLS chỉ fit trên Train; lưới kiểm chứng siêu tham số chỉ đánh giá trên Validation (`866..1051`).
3. **Numerical Honesty**: 100% số liệu trong báo cáo, Notebooks và Web App trích xuất trực tiếp từ kết quả chạy thật trên `data/raw/CTR.VN.csv`.
