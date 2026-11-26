# StockVision: Dự đoán Giá Cổ phiếu Đa bước (`CTR.VN`) với LSTM, 1D-CNN & Giao diện Streamlit

> **Cổ phiếu nghiên cứu duy nhất**: Tổng Công ty CP Công trình Viettel (`CTR.VN` - Sàn HOSE, đơn vị VND, biên độ $\pm 7\%$, 1,238 phiên `2022-02-23` $\to$ `2026-11-20`).
> **Cấu hình chuỗi thời gian**: Lookback cố định **$L = 5$ phiên (1 tuần giao dịch)** | Chân trời dự báo **$H \in \{1, 5, 7\}$** | **4 đặc trưng trực giao dừng $I(0)$ rút gọn**.
> **4 Mô hình đối đầu**: **Linear Regression**, **ARIMA(5,1,0)**, **LSTM**, **1D-CNN**.
> **2 Nhánh đánh giá chéo & 2 Chiến lược**: `main` (Expanding Window CV) và `rolling` (Fixed Rolling Window CV 600 phiên) qua **TH1: Cold Start** và **TH2: Warm Start**.
> **Giao diện tương tác**: Ứng dụng web **Streamlit (`app.py`)** nạp trực tiếp trọng số thật phục vụ Backtest và Live Forecast.

---

## 1. Cấu trúc Dự án Thực tế (Repository Structure)

```text
Stock-Forecasting/
├── app.py                              # Giao diện Web tương tác Streamlit (Backtest & Live Forecast CTR.VN)
├── config/
│   └── default_config.yaml             # Cấu hình chuẩn: ticker=CTR.VN, lookback=5, horizon=5
├── data/
│   └── raw/CTR.VN.csv                  # Cache nến ngày 5 năm CTR.VN (1,238 phiên, VND)
├── docs/                               # Tài liệu hướng dẫn kỹ thuật (time_series.md, dl_flow.md, dl_training.md, dl_data.md)
├── notebooks/
│   ├── 01_eda.ipynb                    # EDA chuyên sâu CTR.VN, kiểm định ADF/KPSS, chu kỳ 5 phiên & PACF
│   ├── 02_feature_engineering.ipynb    # Tiền xử lý, rút gọn 4 đặc trưng I(0) trực giao & Tensor 3D (L=5)
│   ├── 03_modeling.ipynb               # Đối đầu 4 mô hình đơn bước H=1 + Expanding / Rolling CV (TH1 vs TH2)
│   └── 04_multi_step_extension.ipynb   # Mở rộng đa bước H=5 và H=7 trên L=5, lan truyền sai số h=1..7
├── outputs/
│   └── published/
│       ├── models/                     # Checkpoints đã huấn luyện thật (.pt, .pkl) phục vụ suy luận trên app.py
│       ├── eda/                        # 9 biểu đồ EDA trên dữ liệu Train của CTR.VN
│       ├── plots/                      # Toàn bộ biểu đồ thực nghiệm chuẩn công bố 200-300 DPI
│       └── *.csv                       # Bảng kết quả thực đo Single-Split, Expanding CV, Rolling CV, H=5/7
├── report/
│   ├── index.html                      # Báo cáo kỹ thuật tổng hợp HTML
│   └── walkthrough.html                # Bản sao đồng bộ báo cáo nghiệm thu
├── scripts/                            # Scripts chạy thực nghiệm, build 4 notebooks & dựng HTML
├── src/                                # Mã nguồn Clean Architecture (datasets, models, training, predict, evaluation, utils)
├── tests/                              # Bộ kiểm thử tự động PyTest
├── AGENTS.md                           # Quy chuẩn kỹ thuật và ràng buộc chống leakage
├── DEFINE.md                           # Tài liệu đặc tả bài toán, Input/Output & tiêu chí nghiệm thu
├── DESIGN.md                           # Tài liệu thiết kế kiến trúc hệ thống
├── DESCRIPTION.md                      # Phiếu đăng ký đề tài
├── walkthrough.md                      # Tài liệu sống duy nhất theo dõi phương pháp & số liệu thực nghiệm
└── requirements.txt                    # Thư viện Python phụ thuộc (kèm Streamlit)
```

---

## 2. Kiến trúc Luồng Thực thi (Pipeline Flowchart)

```mermaid
flowchart TD
 A["Yahoo Finance / CSV Cache"] -->|"1,238 nến CTR.VN (2022-2026, VND)"| B["src/datasets/collection.py"]
 B -->|"Lưu snapshot bất biến"| C[("data/raw/CTR.VN.csv")]
 C --> D["src/datasets/validation.py & splitting.py"]

 subgraph S1["1. Khóa ranh giới chống rò rỉ"]
 D --> E["Chronological 70/15/15 (866 / 185 / 187) + Expanding (main) / Rolling (rolling)"]
 E --> F["src/datasets/eda.py (Chỉ chạy trên Train)"]
 end

 subgraph S2["2. Rút gọn 4 Đặc trưng I(0) & Cửa sổ L=5"]
 F --> G["4 features: log_return, intraday_spread, volume_ratio, trend_dist_ma20"]
 G --> H["Cắt Sliding Window cố định L=5 -> H in {1, 5, 7}"]
 end

 subgraph S3["3. Huấn luyện Đối đầu 4 Mô hình"]
 H --> BL["Baselines: Linear Regression & ARIMA(5,1,0)"]
 H --> DL["Deep Learning trên Log-Return I(0): LSTM & 1D-CNN (TH1 Cold vs TH2 Warm)"]
 DL & BL --> CKPT[("outputs/published/models/")]
 end

 subgraph S4["4. Đánh giá, Báo cáo & Giao diện Streamlit"]
 CKPT --> MET["RMSE, MAE, MAPE, R2, DA (VND)"]
 CKPT --> UI["app.py (Streamlit Backtest & Live Forecast)"]
 MET --> LIVE["walkthrough.md & report/index.html"]
 end
```

---

## 3. Bảng Kết quả Thực nghiệm `CTR.VN` (`L = 5`)

Dữ liệu kiểm định trên Holdout Test (`187` phiên, `2026-03-05` $\to$ `2026-11-20`, đơn vị VND):

### 3.1. Dự báo Đơn bước ($H = 1$, Case Split 1: Chronological 70/15/15)

| Mô Hình | RMSE (VND) | MAE (VND) | MAPE (%) | $R^2$ Score | Directional Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **1,204.71** | 855.73 | 1.18% | **0.928** | 41.71% |
| **ARIMA(5,1,0)** | 1,212.08 | **854.10** | **1.18%** | 0.927 | 40.64% |
| **LSTM** | 1,220.12 | 880.15 | 1.21% | 0.926 | **48.66%** |
| **1D-CNN** | 1,270.22 | 945.42 | 1.31% | 0.920 | 34.22% |

### 3.2. Mở rộng Đa bước ($H = 5$ & $H = 7$, Lookback $L = 5$)

| Chân Trời | Mô Hình | RMSE (VND) | MAE (VND) | MAPE (%) | $R^2$ Score | Directional Acc (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **H=5** | **Linear Regression** | 2,114.38 | 1,558.24 | 2.15% | 0.751 | 39.78% |
| **H=5** | **ARIMA(5,1,0)** | **2,099.07** | **1,531.34** | **2.11%** | **0.755** | 45.14% |
| **H=5** | **LSTM** | 2,107.00 | 1,535.37 | 2.11% | 0.753 | **49.62%** |
| **H=5** | **1D-CNN** | 2,147.19 | 1,599.21 | 2.20% | 0.743 | 44.37% |
| **H=7** | **Linear Regression** | 2,429.85 | 1,768.22 | 2.44% | 0.655 | 39.86% |
| **H=7** | **ARIMA(5,1,0)** | 2,411.39 | 1,736.70 | 2.39% | 0.660 | 45.15% |
| **H=7** | **LSTM** | **2,393.25** | **1,707.14** | **2.34%** | **0.665** | 53.43% |
| **H=7** | **1D-CNN** | 2,439.72 | 1,737.54 | 2.38% | 0.652 | **53.67%** |

Chi tiết đầy đủ Expanding Window CV (`main`), Fixed Rolling Window CV (`rolling`), TH1 Cold vs TH2 Warm Start và lan truyền sai số $h = 1 \dots 7$ được ghi nhận trong [walkthrough.md](./walkthrough.md) và [report/index.html](./report/index.html).

### 3.3. Thời gian Tính toán & Tiêu thụ Tài nguyên (CPU Benchmark, $B = 1, L = 5$)

Thực đo trên CPU 20 luồng (`PyTorch 2.14.0+cpu`, `CUDA: False`, nguồn `outputs/published/model_benchmark_resources.csv`):

| Chân Trời | Mô Hình | Số Tham Số | Artifact Đĩa (KB) | Thời Gian Train (s) | Độ Trễ 1 Lần P50 (ms) | Đỉnh RAM Suy Luận (KB) | Batch Test (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **H=1** | **Linear Regression** | 6 | 0.63 | 0.0031 | **0.0548** | 2.90 | 0.223 |
| **H=1** | **ARIMA(5,1,0)** | 6 | 5,644.77 | 0.0915 | 2.6044 | 838.32 | 1,197.225 |
| **H=1** | **LSTM** | 12,961 | 55.15 | 2.0183 | 0.3189 | **2.80** | 3.869 |
| **H=1** | **1D-CNN** | 1,793 | 13.62 | 2.2048 | 0.1966 | 3.04 | 2.037 |
| **H=5** | **Linear Regression** | 30 | 1.35 | 0.0028 | **0.0754** | 2.92 | 0.217 |
| **H=5** | **ARIMA(5,1,0)** | 6 | 5,644.77 | 0.0898 | 2.6514 | 846.72 | 1,201.504 |
| **H=5** | **LSTM** | 13,093 | 55.65 | 1.6945 | 0.1977 | **2.80** | 1.927 |
| **H=5** | **1D-CNN** | 1,861 | 13.87 | 1.8106 | 0.1200 | 2.97 | 2.091 |
| **H=7** | **Linear Regression** | 42 | 1.71 | 0.0026 | **0.0666** | 2.95 | 0.198 |
| **H=7** | **ARIMA(5,1,0)** | 6 | 5,644.77 | 0.0750 | 2.2362 | 850.97 | 1,194.021 |
| **H=7** | **LSTM** | 13,159 | 55.90 | 1.6978 | 0.2547 | **2.80** | 2.113 |
| **H=7** | **1D-CNN** | 1,895 | 14.00 | 1.7257 | 0.1275 | 3.04 | 1.731 |

---

## 4. Hướng dẫn Cài đặt & Vận hành

### 4.1. Cài đặt Môi trường
Yêu cầu Python $\ge 3.12$:
```powershell
pip install -r requirements.txt
```

### 4.2. Chạy Giao diện Web Tương tác Streamlit (`app.py`)
```powershell
streamlit run app.py
```
Ứng dụng được tinh gọn thành **3 Tab**, tích hợp **Plotly tương tác** (zoom, hover xem giá từng phiên, bật/tắt đường trên legend), chế độ **Nến Nhật (OHLC + Volume)** thích ứng Dark/Light Mode và lựa chọn **Direct vs. Recursive ("4 cũ + 1 mới")** cho đa bước $H \in \{5, 7\}$:
- **Tab 1 — Dự báo Thực tế & Nến Nhật (Live `CTR.VN`)**: Tự động kéo dữ liệu mới nhất từ Yahoo Finance API (`CTR.VN`, cache 15 phút, tự lọc nhiễu `Volume=0`), khóa 5 phiên đóng cửa thực tế ở dạng chỉ đọc (tùy chọn bật What-If giả lập), khám phá Nến Nhật với khung `3M / 6M / 1Y / 5 năm + Rangeslider`, `MA20 / MA50`, biên độ HOSE $\pm 7\%$, đo độ trễ `ms` và bảng dữ liệu thô OHLCV.
- **Tab 2 — Kiểm định Lịch sử (Backtest Holdout Test)**: Chọn mô hình, chân trời $H \in \{1, 5, 7\}$, chiến lược (`Single-Split 70/15/15`, `Expanding CV - main`, `Rolling CV - rolling`), xem Nến Nhật kèm `MA20`, trượt qua từng Origin trên 187 phiên Holdout Test niêm phong để đối chiếu quỹ đạo thực tế và độ trễ 1 lần suy luận (`ms`).
- **Tab 3 — Bảng Hiệu năng, Tài nguyên & EDA**: Xem trực tiếp ma trận kết quả thực nghiệm (gồm đối chiếu Direct vs Recursive), bảng benchmark thời gian/RAM/Disk và đồ thị chẩn đoán.

### 4.3. Chạy Bộ Kiểm thử Tự động (PyTest)
```powershell
pytest tests/ -q
```

### 4.4. Tái lập Thực nghiệm, Benchmark, Notebooks & Báo cáo HTML
```powershell
python scripts/run_pure_h1_experiments.py
python scripts/run_pure_multistep_experiments.py
python scripts/run_recursive_vs_direct.py
python scripts/run_benchmark_resources.py
python scripts/build_all_4_notebooks.py --branch main
python scripts/build_full_report_html.py
```
Mở trực tiếp [report/index.html](report/index.html) trên trình duyệt để xem báo cáo kỹ thuật đầy đủ.

---

## 5. Cam kết Kỹ thuật & Chống Rò rỉ Thông tin

1. **Strictly Chronological Split**: Phân chia Train / Validation / Test hoàn toàn theo trình tự thời gian, tuyệt đối không xáo trộn chuỗi.
2. **Train-Only Fitting**: Mọi bộ chuẩn hóa (`MinMaxScaler`, mean/std cục bộ, tham số ARIMA) chỉ fit trên vùng dữ liệu quá khứ hợp lệ.
3. **Numerical Accuracy**: Toàn bộ số liệu đều được đo từ log/CSV thực nghiệm thực tế trên `data/raw/CTR.VN.csv`, 0 emoji, 0 mô hình cũ ngoài phạm vi.
