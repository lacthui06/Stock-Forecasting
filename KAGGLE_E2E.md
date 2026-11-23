# Kaggle E2E · H=1, 5, 7

Chạy lại Linear Regression, ARIMA(5,1,0), LSTM và 1D-CNN trên NVDA, VIC.VN và CTR.VN từ mã nguồn main tại commit 3c1859c. Chạy lần lượt từng cell trong một Kaggle Notebook.

## 1. Lấy source và cài thư viện

Bật Internet cho bước clone và cài thư viện. Nếu repo yêu cầu quyền truy cập, tải bản source đúng commit lên Kaggle Dataset rồi sao chép vào thư mục làm việc. Các script hiện dùng CPU, nên có thể để Accelerator là None.

```python
%cd /kaggle/working
!git clone https://github.com/lacthui06/Stock-Forecasting.git
%cd /kaggle/working/Stock-Forecasting
!git checkout --detach 3c1859cf7129c393727d7547ab98eddeb7dc2395
%pip install -r requirements.txt
```

Nếu Kaggle yêu cầu khởi động lại kernel sau khi cài, chạy lại lệnh %cd vào repo trước bước tiếp theo.

## 2. Gắn dữ liệu giá

Trong Kaggle, chọn **Add Input** và gắn dataset chứa ba CSV gốc. Repo chỉ track data/raw/.gitkeep. Đổi DATASET_DIR thành thư mục Kaggle chứa trực tiếp các file. Mỗi CSV cần cột đầu là ngày giao dịch và có cột Close. Dùng snapshot gốc để tái lập số liệu. Nếu dùng snapshot khác, ngày chia và điểm có thể thay đổi.

```python
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

DATASET_DIR = Path("/kaggle/input/stockvision-prices")
raw = Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)
for ticker in ("NVDA", "VIC.VN", "CTR.VN"):
    source = DATASET_DIR / f"{ticker}.csv"
    if not source.is_file():
        raise FileNotFoundError(source)
    frame = pd.read_csv(source, index_col=0, parse_dates=True).dropna()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{ticker}: ngày giao dịch phải hợp lệ, duy nhất và tăng dần")
    close = pd.to_numeric(frame["Close"], errors="raise")
    if len(close) < 200 or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError(f"{ticker}: thiếu phiên hoặc Close không hợp lệ")
    shutil.copy2(source, raw / source.name)
    print(ticker, len(close), close.index.min().date(), close.index.max().date())
Path("outputs/published/plots").mkdir(parents=True, exist_ok=True)
```

## 3. Train → Validation → Test

Chạy H=1 trước. Script chạy benchmark theo một lần chia và thêm expanding-window CV H=1. Phần CV có validation theo từng fold và lượt đánh giá cuối trên đoạn test 15% giữ lại. H=5/7 chạy benchmark riêng với mốc 70/15/15. Script H=5/7 dùng epoch và learning rate cố định và không xuất bảng validation riêng.

```python
import subprocess
import sys

subprocess.run([sys.executable, "-u", "scripts/run_pure_h1_experiments.py"], check=True)
subprocess.run([sys.executable, "-u", "scripts/run_pure_multistep_experiments.py"], check=True)
```

Hai script chạy từ đầu. Riêng notebook 04_multi_step_extension đọc các CSV và ảnh đã có. LSTM/CNN và Linear Regression xuất H giá trị trong một lượt khi H=5/7. ARIMA fit trên chuỗi train và dự báo H bước từ cùng mô hình.

**Ranh giới H=5/7 ở commit này.** Script gốc tạo cửa sổ trên cả chuỗi rồi dùng X_all[:split_idx] và Y_all[:split_idx]. Với H > 1, tối đa H−1 nhãn train cuối có thể chạm sang Validation. Để chạy bản giữ toàn bộ nhãn Train trước ranh giới, chỉnh hai dòng tạo Train trong bản clone Kaggle thành đoạn dưới đây **trước khi chạy bước 3**. Kết quả của bản này có thể khác kết quả công bố trên main.

```python
# Trong scripts/run_pure_multistep_experiments.py, bên trong vòng for (L, H)
X_tr, Y_tr = make_w(c_vals[:n_tr], L, H)
```

## 4. Kiểm tra và tải kết quả

Chạy ngay sau khi hai script hoàn tất. H=1 single split dự kiến 24 dòng (3 mã × 2 lookback × 4 mô hình). H=5/7 dự kiến 48 dòng (3 mã × 2 lookback × 2 horizon × 4 mô hình). CSV theo bước chỉ ghi H=7, dự kiến 42 dòng (3 mã × 2 lookback × 7 bước).

```python
from IPython.display import display, FileLink

out = Path("outputs/published")
expected = {
    "h1_single_step_results.csv": 24,
    "h1_cv_expanding_results.csv": None,
    "multistep_h5_h7_results.csv": 48,
    "multistep_step_by_step_metrics.csv": 42,
}
for name, expected_rows in expected.items():
    result = pd.read_csv(out / name)
    assert len(result) > 0 and (expected_rows is None or len(result) == expected_rows), name
    print(name, len(result))
    display(result.head())

archive = shutil.make_archive("/kaggle/working/stockvision-h1-h5-h7", "zip", root_dir=out)
display(FileLink(archive))
```

File ZIP chứa CSV và biểu đồ trong outputs/published. Có thể tải từ phần Output của Kaggle sau khi lưu phiên chạy.
