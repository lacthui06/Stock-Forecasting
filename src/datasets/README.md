# Phân hệ Dữ liệu & Tiền xử lý (Data Engineering & Preprocessing)

Phân hệ `src/datasets/` quản lý toàn bộ vòng đời dữ liệu từ thu thập nến thô, kiểm toán chất lượng, phân chia ranh giới thời gian chống rò rỉ (anti-leakage), phân tích khám phá (EDA) đến cắt cửa sổ trượt (sliding windows).

---

## 1. Danh mục các Module

| Module | Mô tả vai trò |
| :--- | :--- |
| [schema.py](schema.py) | Định nghĩa các cấu trúc dữ liệu bất biến: `Snapshot`, `SplitManifest`, `QualityReport`, `ReviewPolicy`, `ADFResult`, `EDAReport`. |
| [collection.py](collection.py) | Tải nến ngày `NVDA` qua `yfinance`, lưu trữ cache bất biến kèm mã băm SHA256 (`data/raw/NVDA_5y.csv`). |
| [validation.py](validation.py) | Kiểm định tối thiểu tính toàn vẹn: thứ tự ngày đơn điệu tăng, không trùng lặp, giá `Close > 0`, phát hiện khoảng trống giao dịch (gaps). |
| [splitting.py](splitting.py) | Khóa ranh giới thời gian 70% Train / 15% Validation / 15% Test trước khi phân tích; kiểm tra `assert_no_leak`. |
| [eda.py](eda.py) | Thực hiện kiểm định nghiệm đơn vị ADF, KPSS, phân tích chu kỳ, ACF/PACF, phân phối và xuất 6 biểu đồ khổ ngang 14 inch (300 DPI) tại thư mục run. |
| [cleaning.py](cleaning.py) | Thực thi chính sách làm sạch được con người phê duyệt (`ReviewPolicy`), kiểm tra ngưỡng IQR từ tập Train, ghi log thay đổi. |
| [features.py](features.py) | Trích xuất đặc trưng nguyên nhân (causal features), đảm bảo chỉ sử dụng thông tin quá khứ tại thời điểm $t$. |
| [scaling.py](scaling.py) | Khởi tạo và fit `MinMaxScaler` **chỉ trên tập Train**, lưu trữ `ScalerState` dạng JSON để inverse transform về thang USD thực tế. |
| [windows.py](windows.py) | Cắt chuỗi trượt thời gian $X \in (B, 60, 1) \to Y \in (B, 5)$, đóng gói `WindowSet` và cung cấp PyTorch `WindowDataset` / `DataLoader`. |

---

## 2. Ràng buộc chống Rò rỉ Dữ liệu (No Data Leakage Invariants)

1. **Khóa ranh giới trước khi tiền xử lý**: Phân chia Train/Val/Test tuyệt đối theo trục thời gian trước bất kỳ thao tác phân tích hay chuẩn hóa nào.
2. **Train-Only Scaling**: `MinMaxScaler` chỉ được fit trên giá trị `Close` của tập Train ($N=877$). Không sử dụng bất kỳ quan sát nào của tập Validation hay Test trong quá trình tính toán $min$ và $scale$.
3. **Target Boundary Safety**: Mục tiêu dự đoán $Y$ của cửa sổ tại điểm gốc $t$ tuyệt đối không được vượt qua ranh giới kết thúc của phân vùng tương ứng.
