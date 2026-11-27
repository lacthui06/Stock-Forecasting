# Mã nguồn StockVision (`src/`) — Dự báo Giá Cổ phiếu Đa bước (`CTR.VN`)

## 1. Thông tin chung

- **Tên mô-đun:** `src` — StockVision (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND).
- **Nhánh Git chính thức:** `main` (Expanding Window CV) & `rolling` (Fixed Rolling Window CV 600 phiên).
- **Vị trí thư mục:** `src/`
- **Kiến trúc:** Clean Architecture phân tầng 6 lớp (`L0 Foundation → L5 Presentation`).

---

## 2. Mục đích & Vai trò

Thư mục `src/` chứa toàn bộ mã nguồn lõi phục vụ thu thập dữ liệu, kiểm định tính dừng EDA, rút gọn đặc trưng $I(0)$, đóng gói cửa sổ trượt `L = 5`, khởi tạo & huấn luyện 4 mô hình đối đầu (`Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`), suy luận đơn/đa bước (`Direct` & `Recursive`) và tính toán metrics VND. Mục tiêu của tài liệu là giúp người đọc nắm nhanh luồng xử lý, hợp đồng vào/ra và ranh giới từng package mà không cần đọc hết từng dòng code.

### Trách nhiệm và ranh giới

- **`utils/` (`L0 Foundation`)**: Quản lý cấu hình YAML, seed, logging, atomic I/O và hệ thống ngoại lệ (`ShapeError`, `LeakageError`, `ConfigError`).
- **`datasets/` (`L1 Data`)**: Nạp snapshot `CTR.VN`, khóa chronological split `70/15/15`, EDA train-only, trích 4 biến dừng $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`), scaling và tạo cửa sổ trượt.
- **`models/` & `training/` (`L2 Modeling`)**: Định nghĩa 4 mô hình đối đầu, kiểm tra hợp đồng tensor `(B, L, C)`, hỗ trợ huấn luyện và lưu/nạp checkpoint `.pt`.
- **`predict/` (`L3 Inference`)**: Điều phối suy luận `H = 1`, Direct `H = 5, 7`, Recursive cuốn chiếu `"4 cũ + 1 mới"` và backtest rolling-origin.
- **`evaluation/` (`L4 Evaluation`)**: Độc lập với `L2`, chỉ đọc mảng giá thực tế & dự báo để tính 5 metrics VND (`RMSE`, `MAE`, `MAPE`, `R²`, `DA`) và xuất biểu đồ.

Đặc tả yêu cầu đầy đủ ghi tại [DEFINE.md](../DEFINE.md); thiết kế hệ thống ghi tại [DESIGN.md](../DESIGN.md); nhật ký số liệu thực nghiệm ghi tại [walkthrough.md](../walkthrough.md).

---

## 3. Khởi tạo & Cơ chế hoạt động

### 3.1. Đầu vào (Input Contract)

- **Nguồn dữ liệu**: `data/raw/CTR.VN.csv` (`1,238` phiên từ `2022-02-23` đến `2026-11-20`, đơn vị VND, sàn HOSE $\pm 7\%$).
- **Phân chia mặc định (`Single-Split`)**: `866` Train (`70%`) / `185` Validation (`15%`) / `187` Holdout Test (`15%`), tuyệt đối `no shuffle`.
- **Hợp đồng Tensor đầu vào**:
  - `LSTMForecaster` & `CNN1DForecaster` (chính thức `1F log_return`): `(Batch, 4, 1)` với `input_dim = 1` (4 bước `log_return` liên tiếp từ `L = 5` giá `Close`).
  - Nhánh đối chứng `4F` (`input_ablation`): `(Batch, 5, 4)` với `input_dim = 4`; nhánh `Close gốc C`: `(Batch, 5, 1)`.
  - `LinearRegressionBaseline`: `(Batch, 5)` giá `Close` chuẩn hóa Z-score theo tập Train.
  - `ArimaBaseline(5, 1, 0)`: chuỗi 1D `Close`.

### 3.2. Luồng xử lý 5 bước

**Bước 1.** Đọc cấu hình từ `config/default_config.yaml` (`ticker=CTR.VN`, `lookback=5`, `epochs=20`, `lr=0.005`, `hidden_dim=32`, `dropout=0.1`).

**Bước 2.** Khóa ranh giới thời gian bằng `splitting.lock_split` (hoặc chia 3 Fold CV `main` / `rolling`), chạy EDA (`adf`, `kpss`, `PACF`) chỉ trên Train.

**Bước 3.** Chuyển đổi dữ liệu (`1F log_return` làm luồng chính, đối chứng với `4F I(0)` và `Close gốc C`), đóng gói cửa sổ `L = 5 → H ∈ {1, 5, 7}` đảm bảo toàn bộ nhãn thuộc split đích.

**Bước 4.** Huấn luyện 4 mô hình đối đầu (`TH1 Cold Start`: `20 epochs, lr=0.005, Adam, HuberLoss`; `TH2 Warm Start`: kế thừa `state_dict` fine-tune `12 epochs, lr=0.002`), theo dõi Learning Curves và kiểm chứng siêu tham số trên Validation `866..1051`.

**Bước 5.** Suy luận (`Direct` & `Recursive`), khôi phục giá VND ($\hat{P}_{t+h} = P_t \exp(\hat{r}_{t+h})$), tính 5 metrics VND, lưu checkpoints vào `outputs/published/models/` kèm `registry.json` cho `app.py` và xuất báo cáo HTML.

### 3.3. Đầu ra và nơi bàn giao (Output Contract)

- **`outputs/published/models/`**: Checkpoints `.pt` (PyTorch), `.pkl` (ARIMA), `.json` (Linear Regression) kèm hash SHA256 trong `registry.json`.
- **`outputs/published/*.csv`**: `h1_single_step_results.csv`, `h1_cv_expanding_results.csv`, `rolling_cv_th1_th2_results.csv`, `multistep_h5_h7_results.csv`, `multistep_h5_cv_th1_th2_results.csv`, `multistep_h7_cv_th1_th2_results.csv`, `multistep_direct_vs_recursive.csv`, `input_ablation_results.csv`, `learning_curves_history.csv`, `model_benchmark_resources.csv`.
- **`outputs/published/plots/` & `eda/`**: Toàn bộ biểu đồ 200–300 DPI không đè chữ.

### 3.4. Tệp, điểm gọi và nhiệm vụ

| Module / Tệp | Điểm phụ trách chính | Công việc đảm nhiệm |
| :--- | :--- | :--- |
| [datasets/README.md](datasets/README.md) | `collection.py`, `splitting.py`, `eda.py`, `features.py`, `windows.py` | Tải cache CSV, khóa chronological split, ADF/KPSS, tạo 4 biến $I(0)$ và cắt cửa sổ nhân quả. |
| [models/README.md](models/README.md) | `LSTMForecaster`, `CNN1DForecaster`, `LinearRegressionBaseline`, `ArimaBaseline` | Định nghĩa kiến trúc 4 mô hình, kiểm tra shape `(B, 4, 1)` và factory khởi tạo. |
| [training/trainer.py](training/trainer.py) | `fit`, `save_checkpoint`, `load_checkpoint` | Quản lý vòng lặp PyTorch, Early Stopping/Optuna tuning (tầng thư viện) và lưu/nạp checkpoint. |
| [predict/forecaster.py](predict/forecaster.py) | `rollout_linear_recursive`, `rollout_torch_logreturn_recursive` | Điều phối dự báo Direct và Recursive cuốn chiếu `"4 cũ + 1 mới"`. |
| [evaluation/metrics.py](evaluation/metrics.py) | `calculate_metrics`, `plots.py` | Tính RMSE, MAE, MAPE, $R^2$, Directional Accuracy (VND) và sinh đồ thị. |
| [utils/config.py](utils/config.py) | `load_config`, `validate_config`, `errors.py` | Kiểm soát cấu hình YAML, seed cố định và hệ thống exception chuẩn. |

### 3.5. Tình huống sử dụng & Kiểm chứng nhanh

```powershell
# Chạy toàn bộ 96 ca kiểm thử (config, anti-leakage, tensor shapes, checkpoint, metrics)
pytest tests/ -q

# Chạy ứng dụng Web Streamlit (nạp trực tiếp checkpoints thật từ registry.json)
streamlit run app.py
```

### 3.6. Điều kiện cần kiểm tra

- Không thay đổi biên Split sau khi đã xem tập Validation/Test; mọi scaler chỉ `fit` trên tập Train.
- Không đọc dữ liệu hoặc báo cáo từ nhánh cũ (`NVDA`, `L=60`, `BiLSTM`) vào luồng công bố `CTR.VN` hiện hành.

---

## 4. Thảo luận kỹ thuật & Quyết định thiết kế

### 4.1. Vì sao tách 6 lớp Clean Architecture?
Tách riêng `L1 Data`, `L2 Modeling`, `L3 Inference`, `L4 Evaluation` giúp đổi mô hình hoặc đổi chiến lược đầu vào (`1F` vs `4F` vs `Close C`) mà không làm vỡ logic đánh giá hay giao diện `app.py`.

### 4.2. Vì sao chọn `1F log_return` (`input_dim=1`) làm cấu hình chính?
Thực nghiệm đối chứng 3 Case Đầu vào (`scripts/run_input_ablation.py`) trên Holdout Test chứng minh: dùng `Close gốc C` (`MinMaxScaler`) bị bão hòa OOD (`R² = -0.182` tại `H=7`), dùng cả `4F I(0)` bị nhiễu thanh khoản/spread trên tập ngắn `866` mẫu (`LSTM H=7 R² = 0.428`), trong khi `1F log_return` giữ vững `R² = 0.925` (`H=1`), `0.757` (`H=5`) và `0.662` (`H=7`).

### 4.3. Vì sao chạy cố định `20 epochs` (`TH1`) & `20 → 12 epochs` (`TH2`)?
Đường cong Learning Curves (`outputs/published/learning_curves_history.csv`) và lưới kiểm chứng Validation Audit (`ctr_val_hyperparam_audit.png`) xác nhận cấu hình gọn `hidden=32, lr=0.005, 20 epochs` hội tụ êm, không bị overfit và tránh việc phải phụ thuộc tập Validation khi gộp `Train + Val (0..1051)` ở bước Holdout Test của `Expanding CV` & `Rolling CV`.
