# Module `datasets` — Thu thập, Kiểm định & Chuẩn bị Chuỗi thời gian (`CTR.VN`)

## 1. Thông Tin Mô-đun (Name & Metadata)

- **Tên mô-đun:** `src/datasets` — StockVision (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND).
- **Nhánh áp dụng:** `main` (Expanding Window CV) & `rolling` (Fixed Rolling Window CV 600 phiên).
- **Tệp tài liệu chính thức:** `src/datasets/README.md`

---

## 2. Mục Đích (Purpose)

Module phụ trách toàn bộ giai đoạn tiền xử lý dữ liệu chuỗi thời gian tài chính: thu thập & lưu trữ cache bất biến `CTR.VN.csv`, kiểm tra schema, khóa ranh giới thời gian chống rò rỉ dữ liệu, chạy EDA kiểm định tính dừng (`ADF/KPSS`, `PACF`) chỉ trên Train, trích xuất 4 đặc trưng $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`), chuẩn hóa train-only và cắt cửa sổ trượt `L = 5`.

**Trách nhiệm và ranh giới:**
- `datasets` chỉ cung cấp chuỗi đã kiểm chứng, split manifest, scaler và `WindowSet` / `DataLoader`; không khởi tạo hay huấn luyện mô hình (`models` / `training` đảm nhiệm).
- Thiết kế tổng thể xem tại [DESIGN.md](../../DESIGN.md) và [src/README.md](../README.md).

---

## 3. Khởi Tạo Dữ Liệu & Luồng Tiền Xử Lý

### 3.1. Luồng Xử lý 5 Bước (Anti-Leakage Data Pipeline)

1. **Nạp & Cache bất biến (`collection.py`, `validation.py`)**: Đọc `data/raw/CTR.VN.csv` (`1,238` phiên từ `2022-02-23` đến `2026-11-20`, `auto_adjust=False`), kiểm tra đơn điệu ngày, không trùng phiên, `Close > 0`.
2. **Khóa ranh giới thời gian (`splitting.py`)**: Chia tuần tự `70% Train (866) / 15% Val (185) / 15% Holdout Test (187)` (`no shuffle`), hoặc phân vùng 3 Fold cho `Expanding CV` (`main`) và `Rolling CV` (`rolling`).
3. **EDA Train-Only (`eda.py`)**: Kiểm định nghiệm đơn vị `ADF`/`KPSS` trên giá `Close` ($I(1)$) vs `log_return` ($I(0)$), phân rã mùa vụ tuần (5 phiên) và `PACF` xác nhận `L = 5`.
4. **Kỹ thuật Đặc trưng & Kiểm toán Đa cộng tuyến (`features.py`)**: Trích xuất nhân quả `build_quantitative_features(df, reduced=True)` gồm 4 biến $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`) để kiểm toán Heatmap chung 9×9 và phục vụ đối chứng 3 Case Đầu vào (`1F` vs `4F` vs `Close gốc C`).
5. **Scaling & Windowing (`scaling.py`, `windows.py`)**: Chỉ `fit` scaler (`MinMaxScaler`, `StandardScaler`, `Z-score`) trên Train; cắt cửa sổ `L = 5 → H ∈ {1, 5, 7}` bảo đảm mọi nhãn $Y$ nằm trọn trong split đích.

### 3.2. Đầu Vào và Đầu Ra (Input / Output Contract)

| Thành phần | Đầu vào tiếp nhận | Sản phẩm đầu ra | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| **Snapshot & Validation** | Dữ liệu OHLCV `CTR.VN` (`1d`, VND) | `Snapshot` + `QualityReport` | Chặn thiếu ngày, giá âm hoặc sai thứ tự |
| **Splitting** | `DatetimeIndex` (`1,238` phiên) | `SplitManifest` (hashed) | Khóa cố định biên `866 / 185 / 187` |
| **Features & EDA** | `df` lịch sử (Train-only cho thống kê) | `EDAReport`, `4 features I(0)`, `Heatmap 9×9` | Chứng minh đa cộng tuyến `O-H-L-C ~ 1.00` & tính dừng |
| **Windowing** | Chuỗi `Close` / `4F` + `manifest` | `WindowSet` / `WindowDataset` (`(B, 4, 1)` hoặc `(B, 5, F)`) | Bàn giao trực tiếp cho `models` / `training` |

### 3.3. Tệp Mã Nguồn & Bản Đồ Điều Hướng Code (`src/datasets/`)

| Tệp mã nguồn | Ký hiệu / Hàm chính | Việc đảm nhiệm |
| :--- | :--- | :--- |
| [schema.py](schema.py) | `Snapshot`, `SplitManifest`, `QualityReport`, `ReviewPolicy`, `EDAReport` | Định nghĩa dataclass bất biến trao đổi giữa các stage. |
| [collection.py](collection.py) | `collect_stock_data`, `load_snapshot` | Nạp/lưu cache `data/raw/CTR.VN.csv` kèm hash SHA256. |
| [validation.py](validation.py) | `validate_raw_data`, `check_ohlc_integrity` | Kiểm tra schema, ngày đơn điệu, thiếu phiên, `Volume >= 0`. |
| [splitting.py](splitting.py) | `lock_split`, `select_fold`, `recount_split`, `assert_no_leak` | Khóa ranh giới chronological split và phát hiện rò rỉ biên. |
| [eda.py](eda.py) | `run_adf_kpss`, `run_eda_analysis` | Kiểm định tính dừng, phân rã mùa vụ và xuất biểu đồ EDA vào `outputs/published/eda/`. |
| [cleaning.py](cleaning.py) | `apply_review_policy` | Áp dụng chính sách xử lý ngoại lai/thiếu phiên sau duyệt human. |
| [features.py](features.py) | `build_features`, `build_quantitative_features`, `REDUCED_FEATURE_COLUMNS` | Tạo `4` (hoặc `6`) đặc trưng dừng $I(0)$ thuần nhân quả từ OHLCV. |
| [scaling.py](scaling.py) | `fit_minmax_scaler`, `ScalerState` | Fit scaler duy nhất trên Train, lưu/nạp JSON cho `inverse_transform`. |
| [windows.py](windows.py) | `make_windows`, `WindowSet`, `WindowDataset`, `create_dataloaders` | Cắt cửa sổ trượt bảo vệ biên `origin` & `target_dates`. |

---

## 4. Thảo Luận & Quyết Định Kỹ Thuật

- **Vì sao giữ `Close → log_return` (`input_dim=1`) làm đầu vào chính?** Thực nghiệm đối chứng 3 Case (`scripts/run_input_ablation.py`) chứng minh: `Close gốc C` (`MinMaxScaler`) sập xuống `R² = -0.182` ở `H=7` do OOD Shift; đưa cả `4F` vào làm tăng nhiễu thanh khoản/spread trên tập ngắn `866` mẫu (`LSTM H=7 R² = 0.428`); trong khi `1F log_return` giữ vững `R² = 0.925` (`H=1`), `0.757` (`H=5`) và `0.662` (`H=7`).
- **Ranh giới Lookback ở biên Test**: Cửa sổ đầu tiên dự báo phiên Test `1051` lấy 5 phiên cuối của Val (`1046..1050`) làm dữ liệu quá khứ hợp lệ (`causal inference`), hoàn toàn không đọc bất kỳ nhãn Test nào.
