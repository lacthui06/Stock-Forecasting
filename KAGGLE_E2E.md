# Kaggle E2E · H=1, 5, 7

Để chạy thí nghiệm shrinking train trên nhánh `shrinking-train`, xem [Shrinking train mục 4.2](#shrinking-train-mục-42). Các bước ngay dưới đây dành cho benchmark trên `main`.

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

## Shrinking train mục 4.2

**Xem kết quả đã công bố.** Mở [notebook báo cáo](notebooks/04_thuongfeai_forecast_results.ipynb) hoặc tải các bảng trong [thư mục CSV](outputs/published/thuongfeai-section42/). Notebook đã lưu sẵn bảng và hình.

**Chạy lại trên Kaggle.** Qua **Add Input**, gắn đúng một bản source COURSE-WORK từ commit `3082324`. Đường dẫn dưới `/kaggle/input` phải có thư mục tên `course-work` như trong lượt chạy `thuongfeai-forecast`. Source cần có `notebooks/03_modeling.ipynb` và `src/models/`. Cài các thư viện từ `requirements.txt` của bản source và bảo đảm kernel có `nbformat` và `matplotlib-inline`. Bật Internet nếu dùng nguồn giá tải trực tiếp.

Cell chuẩn bị lấy NVDA từ `data/raw/NVDA_*/prices.csv` nếu có, và dùng Yahoo Finance cho VIC.VN, CTR.VN cũng như NVDA khi thiếu file. Cửa sổ 5 năm tải trực tiếp dịch theo ngày chạy. Để tái lập số liệu đã công bố, cần snapshot gốc của cả ba mã. Nếu có snapshot, cấu hình cell `wf6m-prepare` trong bản source dùng ba chuỗi giá từ snapshot đó. Cell bên dưới sẽ xuất `splits.csv` trước khi train. Đối chiếu ngày và số phiên với bản công bố trước khi dùng kết quả để so sánh metric. Mục 4.2 đặt seed PyTorch là 42 và tự chọn CPU hoặc CUDA.

```python
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd
import torch
import torch.nn as nn
from IPython.display import FileLink, display
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import set_matplotlib_formats
from torch.utils.data import DataLoader, TensorDataset

roots = [
    path.parent.parent
    for path in Path("/kaggle/input").rglob("03_modeling.ipynb")
    if "course-work" in path.parts
    and (path.parent.parent / "src/models/lstm.py").is_file()
]
if len(roots) != 1:
    raise RuntimeError(f"Expected one COURSE-WORK source root, found {roots}")

repo = roots[0]
sys.path.insert(0, str(repo))
from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster

notebook = json.loads((repo / "notebooks/03_modeling.ipynb").read_text())
cells = {cell.get("id"): "".join(cell["source"]) for cell in notebook["cells"]}
state = dict(globals(), root_dir=repo)
exec(compile(cells["wf6m-prepare"], "section42-prepare", "exec"), state)

output = Path("/kaggle/working/stockvision-section42")
output.mkdir(exist_ok=True)
state["split_summary_42"].to_csv(output / "splits.csv", index=False)
```

Chạy cell tiếp theo để lấy bảng và hình cho cả ba horizon. Mỗi lượt đặt `H_42` trước khi gọi cell Validation và Holdout.

```python
set_matplotlib_formats("png")
report_notebook = nbf.v4.new_notebook()
report_notebook.cells.append(
    nbf.v4.new_markdown_cell("# StockVision · ThuongFEAI · Validation and six-month holdout")
)
stages = (
    ("Validation", "wf6m-validation", {"validation": "validation_results_42"}),
    ("Holdout", "wf6m-holdout-report", {
        "holdout": "holdout_results_42",
        "holdout_by_step": "lead_results_42",
    }),
)
for horizon in (1, 5, 7):
    run_state = dict(state, H_42=horizon)
    report_notebook.cells.append(nbf.v4.new_markdown_cell(f"## H={horizon}"))
    for stage, cell_id, tables in stages:
        print(f"H={horizon}: starting {stage}", flush=True)
        code = cells[cell_id].replace("(H=5)", f"(H={horizon})")
        with capture_output() as captured:
            exec(compile(code, cell_id, "exec"), run_state)
        for filename, key in tables.items():
            run_state[key].assign(H=horizon).to_csv(
                output / f"{filename}_h{horizon}.csv", index=False
            )
        report = nbf.v4.new_code_cell(f"# Saved {stage} outputs")
        report.outputs = [
            nbf.v4.new_output("display_data", data=item.data, metadata=item.metadata)
            for item in captured.outputs
        ]
        report_notebook.cells.append(report)
        captured.show()
    nbf.write(report_notebook, output / "04_thuongfeai_forecast_results.ipynb")

archive = shutil.make_archive(str(output), "zip", root_dir=output)
display(FileLink(archive))
```

Kiểm tra ZIP có một notebook và 10 CSV. `splits.csv` có 9 dòng dữ liệu. Với mỗi horizon, bảng Validation có 72 dòng, Holdout có 24 dòng và Holdout theo bước có `24 × H` dòng. Số dòng giúp phát hiện bước xuất thiếu. Khi kiểm tra tái lập, đối chiếu thêm các mốc chia, snapshot và giá trị metric.
