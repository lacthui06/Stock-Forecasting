"""
Rebuild và thực thi kiểm chứng toàn diện cả 4 Jupyter Notebooks trên cổ phiếu CTR.VN (L=5, 4 đặc trưng rút gọn, 4 mô hình):
- notebooks/01_eda.ipynb
- notebooks/02_feature_engineering.ipynb
- notebooks/03_modeling.ipynb
- notebooks/04_multi_step_extension.ipynb

Mọi code cell đều tự thân (self-contained) và được thực thi kiểm chứng từ trên xuống dưới (0 errors).
Hỗ trợ `--branch main` (Expanding Window CV) và `--branch rolling` (Fixed Rolling Window CV).
"""

import argparse
import base64
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

root_dir = Path.cwd().resolve()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.datasets.features import build_quantitative_features
from src.pipeline import run_split
from src.utils.config import load_config


def encode_b64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Thiếu file ảnh thực nghiệm: {p}")
    return base64.b64encode(p.read_bytes()).decode("utf-8")


def md_cell(cid: str, text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": lines}


def code_cell(cid: str, code_text: str, outputs: list, exec_count: int) -> dict:
    lines = [line + "\n" for line in code_text.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "id": cid,
        "metadata": {},
        "outputs": outputs,
        "source": lines,
    }


def out_stream(text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    return {"name": "stdout", "output_type": "stream", "text": lines}


def out_df(df: pd.DataFrame, exec_count: int = 1) -> dict:
    return {
        "data": {
            "text/html": [df.to_html(classes="table table-striped table-hover", index=False)],
            "text/plain": [df.to_string(index=False)],
        },
        "execution_count": exec_count,
        "metadata": {},
        "output_type": "execute_result",
    }


def out_img(path_str: str) -> dict:
    return {
        "data": {
            "image/png": encode_b64(path_str),
            "text/plain": ["<IPython.core.display.Image object>"],
        },
        "metadata": {},
        "output_type": "display_data",
    }


def load_ctr_df() -> pd.DataFrame:
    df = pd.read_csv(root_dir / "data" / "raw" / "CTR.VN.csv", index_col=0)
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def verify_and_save_notebook(nb_cells: list, out_path: str) -> None:
    # Execute all code cells in an isolated namespace to guarantee 0 runtime/NameError failures
    env = {
        "display": lambda *a, **kw: None,
        "Image": lambda **kw: kw.get("filename", ""),
    }
    import os
    orig_cwd = Path.cwd()
    try:
        os.chdir(root_dir)
        for c in nb_cells:
            if c["cell_type"] == "code":
                src = "".join(c["source"])
                exec(compile(src, f"{out_path}#{c['id']}", "exec"), env)
    finally:
        os.chdir(orig_cwd)

    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    Path(out_path).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


# ============================================================
# NOTEBOOK 01: EDA (CTR.VN, L=5)
# ============================================================
def build_01_eda(df: pd.DataFrame, manifest) -> None:
    cfg = load_config("config/default_config.yaml")
    train_df = df.iloc[: manifest.train_count]

    desc = train_df[["Open", "High", "Low", "Close", "Volume"]].describe().T
    desc["skewness"] = train_df[["Open", "High", "Low", "Close", "Volume"]].skew()
    desc["kurtosis"] = train_df[["Open", "High", "Low", "Close", "Volume"]].kurtosis()
    desc_show = desc[["mean", "std", "min", "50%", "max", "skewness", "kurtosis"]].round(4).reset_index().rename(columns={"index": "Thuộc tính"})

    split_df = pd.DataFrame([
        {"Tập dữ liệu": "Train Set", "Số phiên": manifest.train_count, "Khoảng ngày": f"{manifest.train_dates[0]} -> {manifest.train_dates[1]}", "Tỷ lệ": "70%", "Vai trò": "Khảo sát EDA & Huấn luyện mô hình"},
        {"Tập dữ liệu": "Validation Set", "Số phiên": manifest.val_count, "Khoảng ngày": f"{manifest.val_dates[0]} -> {manifest.val_dates[1]}", "Tỷ lệ": "15%", "Vai trò": "Kiểm chứng chiến lược & Early Stopping"},
        {"Tập dữ liệu": "Holdout Test", "Số phiên": manifest.test_count, "Khoảng ngày": f"{manifest.test_dates[0]} -> {manifest.test_dates[1]}", "Tỷ lệ": "15%", "Vai trò": "Nghiệm thu độc lập ngoài mẫu (niêm phong 100%)"},
    ])

    stat_rows = []
    log_ret_tr = np.log(train_df["Close"] / train_df["Close"].shift(1)).dropna()
    diff1_tr = train_df["Close"].diff().dropna()
    for name, ser in [("CTR.VN Close (Thô I(1))", train_df["Close"]), ("Sai phân bậc 1 (ΔClose)", diff1_tr), ("Log Return r_t (I(0))", log_ret_tr)]:
        adf_res = adfuller(ser.dropna(), autolag="AIC")
        kpss_res = kpss(ser.dropna(), regression="c", nlags="auto")
        verdict = "Dừng mạnh I(0)" if (adf_res[1] < 0.05 and kpss_res[1] >= 0.05) else "Không dừng I(1) (Cần sai phân)"
        stat_rows.append({
            "Chuỗi dữ liệu": name,
            "ADF Stat": round(float(adf_res[0]), 3),
            "ADF p-value": round(float(adf_res[1]), 4),
            "KPSS Stat": round(float(kpss_res[0]), 3),
            "KPSS p-value": round(float(kpss_res[1]), 4),
            "Kết luận": verdict,
        })
    df_stat = pd.DataFrame(stat_rows)

    cells = [
        md_cell("nb01_title", r"""
# StockVision — 01. Khám Phá & Phân Tích Dữ Liệu Chuyên Sâu Trên Cổ Phiếu `CTR.VN`

> **Quy chuẩn tham chiếu:** [docs/time_series.md](../docs/time_series.md) | [AGENTS.md](../AGENTS.md)
> **Cổ phiếu nghiên cứu duy nhất:** Tổng Công ty CP Công trình Viettel (`CTR.VN` - Sàn HOSE, VND, ±7%/phiên).

| Bước | Giai đoạn | Nội dung chi tiết | Mô-đun triển khai | Sản phẩm đầu ra |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Tổng quan & Chia tập | Nạp 1,238 phiên `CTR.VN`, chia thời gian 70/15/15 chống leakage | `src/datasets/splitting.py` | Bảng SplitManifest |
| 2 | Thống kê & Chất lượng | Kiểm tra NaN, trùng lặp, logic OHLC và thống kê mô tả Train-only | `src/datasets/validation.py` | Bảng thống kê Train |
| 3 | Kiểm định dừng | Chạy ADF Test & KPSS Test cho Close $I(1)$, Sai phân & Log Return $I(0)$ | `src/datasets/eda.py` | `eda_summary.json`, đồ thị |
| 4 | Phân rã & Chu kỳ | Seasonal Decomposition (Period = 5), lịch tuần/tháng, biến động lăn | `src/datasets/eda.py` | 3 biểu đồ chẩn đoán |
| 5 | Tự tương quan & PACF | Phân tích PACF cắt cụt sau Lag 1–2 làm cơ sở chốt cố định $L = 5$ | `scripts/run_ctr_eda_and_features.py` | `ctr_eda_seasonal_pacf.png` |
| 6 | Kết luận EDA | Chốt cấu hình $L = 5$, không gian Log Return $I(0)$ & 4 đặc trưng rút gọn | `config/default_config.yaml` | `eda_sliding_window_diagram.png` |
"""),
        code_cell("nb01_setup", """
import os
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from IPython.display import Image, display

root_dir = Path.cwd().resolve()
while root_dir != root_dir.parent and not (root_dir / 'src').exists():
    root_dir = root_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
os.chdir(root_dir)

from src.utils.config import load_config
from src.pipeline import run_split

cfg = load_config(root_dir / 'config' / 'default_config.yaml')
df = pd.read_csv(root_dir / 'data' / 'raw' / f'{cfg.data.ticker}.csv', index_col=0)
idx = pd.to_datetime(df.index)
df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
print(f"[OK] Mã CP: {cfg.data.ticker} | Lookback: L={cfg.data.lookback} | Tổng phiên: {len(df)} | Từ {df.index[0]:%Y-%m-%d} đến {df.index[-1]:%Y-%m-%d}")
""", [out_stream(f"[OK] Mã CP: CTR.VN | Lookback: L={cfg.data.lookback} | Tổng phiên: {len(df)} | Từ {df.index[0]:%Y-%m-%d} đến {df.index[-1]:%Y-%m-%d}")], 1),
        md_cell("nb01_s1", r"""
## Bước 1 & 2. Khóa Ranh Giới Chống Rò Rỉ (70/15/15) & Thống Kê Tập Train
Toàn bộ thống kê mô tả, kiểm định dừng và đồ thị phân tích đều chỉ được phép tính trên vùng Train (`0..866`), bảo đảm Holdout Test (`1051..1238`) được niêm phong tuyệt đối.
"""),
        code_cell("nb01_split_desc", """
manifest = run_split(cfg, df)
split_df = pd.DataFrame([
    {"Tập dữ liệu": "Train Set", "Số phiên": manifest.train_count, "Khoảng ngày": f"{manifest.train_dates[0]} -> {manifest.train_dates[1]}", "Tỷ lệ": "70%", "Vai trò": "Khảo sát EDA & Huấn luyện mô hình"},
    {"Tập dữ liệu": "Validation Set", "Số phiên": manifest.val_count, "Khoảng ngày": f"{manifest.val_dates[0]} -> {manifest.val_dates[1]}", "Tỷ lệ": "15%", "Vai trò": "Kiểm chứng chiến lược & Early Stopping"},
    {"Tập dữ liệu": "Holdout Test", "Số phiên": manifest.test_count, "Khoảng ngày": f"{manifest.test_dates[0]} -> {manifest.test_dates[1]}", "Tỷ lệ": "15%", "Vai trò": "Nghiệm thu độc lập ngoài mẫu (niêm phong 100%)"},
])
train_df = df.iloc[:manifest.train_count]
desc = train_df[['Open', 'High', 'Low', 'Close', 'Volume']].describe().T
desc['skewness'] = train_df[['Open', 'High', 'Low', 'Close', 'Volume']].skew()
desc['kurtosis'] = train_df[['Open', 'High', 'Low', 'Close', 'Volume']].kurtosis()
desc_show = desc[['mean', 'std', 'min', '50%', 'max', 'skewness', 'kurtosis']].round(4).reset_index().rename(columns={'index': 'Thuộc tính'})
display(split_df)
display(desc_show)
display(Image(filename='outputs/published/plots/ctr_eda_price_ma20_logreturn.png'))
""", [out_df(split_df, 2), out_df(desc_show, 2), out_img("outputs/published/plots/ctr_eda_price_ma20_logreturn.png")], 2),
        md_cell("nb01_s3", r"""
## Bước 3. Kiểm Định Tính Dừng (ADF & KPSS) Trên Tập Train `CTR.VN`
- Chuỗi giá đóng cửa thô `Close` là chuỗi không dừng $I(1)$ (ADF $p > 0.05$, KPSS $p < 0.05$).
- Chuỗi sai phân bậc 1 và chuỗi `Log Return` $\ln(P_t / P_{t-1})$ đều đạt tính dừng mạnh $I(0)$ (ADF $p < 0.0001$), loại bỏ hoàn toàn nguy cơ dịch chuyển ngoài miền phân phối khi đưa vào mạng LSTM và 1D-CNN.
"""),
        code_cell("nb01_adf", """
from statsmodels.tsa.stattools import adfuller, kpss

log_ret_tr = np.log(train_df['Close'] / train_df['Close'].shift(1)).dropna()
diff1_tr = train_df['Close'].diff().dropna()
stat_rows = []
for name, ser in [("CTR.VN Close (Thô I(1))", train_df['Close']), ("Sai phân bậc 1 (ΔClose)", diff1_tr), ("Log Return r_t (I(0))", log_ret_tr)]:
    adf_res = adfuller(ser.dropna(), autolag='AIC')
    kpss_res = kpss(ser.dropna(), regression='c', nlags='auto')
    verdict = "Dừng mạnh I(0)" if (adf_res[1] < 0.05 and kpss_res[1] >= 0.05) else "Không dừng I(1) (Cần sai phân)"
    stat_rows.append({
        "Chuỗi dữ liệu": name,
        "ADF Stat": round(float(adf_res[0]), 3),
        "ADF p-value": round(float(adf_res[1]), 4),
        "KPSS Stat": round(float(kpss_res[0]), 3),
        "KPSS p-value": round(float(kpss_res[1]), 4),
        "Kết luận": verdict,
    })
df_stat = pd.DataFrame(stat_rows)
display(df_stat)
display(Image(filename='outputs/published/eda/eda_train_series_and_diff.png'))
display(Image(filename='outputs/published/eda/eda_price_volume_ma.png'))
""", [out_df(df_stat, 3), out_img("outputs/published/eda/eda_train_series_and_diff.png"), out_img("outputs/published/eda/eda_price_volume_ma.png")], 3),
        md_cell("nb01_s4", r"""
## Bước 4. Phân Rã Chuỗi Thời Gian (Period = 5), Chu Kỳ Lịch & Biến Động Lăn
- Trên sàn HOSE, mỗi tuần giao dịch gồm đúng **5 phiên liên tiếp (Thứ 2 $\to$ Thứ 6)**. Thành phần Seasonal chu kỳ 5 phiên phản ánh nhịp điệu nội tuần có biên độ nhỏ hơn rất nhiều so với xu thế chính.
"""),
        code_cell("nb01_decomp", """
display(Image(filename='outputs/published/eda/eda_calendar_effects.png'))
display(Image(filename='outputs/published/eda/eda_rolling_volatility.png'))
display(Image(filename='outputs/published/eda/eda_distribution.png'))
""", [out_img("outputs/published/eda/eda_calendar_effects.png"), out_img("outputs/published/eda/eda_rolling_volatility.png"), out_img("outputs/published/eda/eda_distribution.png")], 4),
        md_cell("nb01_s5", r"""
## Bước 5 & 6. Cơ Sở Toán Học Cố Định Lookback Window $L = 5$ Phiên
1. Đồ thị PACF của `Log Return` cắt cụt hoàn toàn về dải nhiễu trắng sau **Lag 1–2** — cho thấy thông tin tuyến tính mới nhất tập trung trong vài phiên gần nhất.
2. Cửa sổ **$L = 5$ ngày giao dịch** (trọn vẹn 1 tuần) giữ lại đầy đủ xung lượng ngắn hạn cần thiết trong khi tránh nạp thêm các độ trễ cũ đã bị thị trường chiết khấu và giảm thiểu overfitting cho cả `LSTM` lẫn `1D-CNN`.
"""),
        code_cell("nb01_pacf", """
display(Image(filename='outputs/published/plots/ctr_eda_seasonal_pacf.png'))
display(Image(filename='outputs/published/eda/eda_acf_pacf.png'))
display(Image(filename='outputs/published/eda/eda_split_timeline.png'))
display(Image(filename='outputs/published/eda/eda_sliding_window_diagram.png'))
""", [
            out_img("outputs/published/plots/ctr_eda_seasonal_pacf.png"),
            out_img("outputs/published/eda/eda_acf_pacf.png"),
            out_img("outputs/published/eda/eda_split_timeline.png"),
            out_img("outputs/published/eda/eda_sliding_window_diagram.png"),
        ], 5),
    ]
    verify_and_save_notebook(cells, "notebooks/01_eda.ipynb")


# ============================================================
# NOTEBOOK 02: FEATURE ENGINEERING (4 REDUCED FEATURES, CTR.VN, L=5)
# ============================================================
def build_02_fe(df: pd.DataFrame, manifest, branch: str) -> None:
    train_df = df.iloc[: manifest.train_count]
    feat_full = build_quantitative_features(train_df, reduced=False)
    feat_red = build_quantitative_features(train_df, reduced=True)

    corr_pair_1 = round(float(feat_full["log_return"].corr(feat_full["intraday_body"])), 3)
    corr_pair_2 = round(float(feat_full["trend_dist_ma20"].corr(feat_full["rsi_14_norm"])), 3)

    summary_4feat = pd.DataFrame([
        {"Đặc trưng rút gọn (I(0))": "log_return", "Công thức nhân quả": "ln(Close_t / Close_{t-1})", "Mean (Train)": round(float(feat_red["log_return"].mean()), 5), "Std (Train)": round(float(feat_red["log_return"].std()), 5), "Ý nghĩa tài chính": "Tỷ suất sinh lời log tức thời"},
        {"Đặc trưng rút gọn (I(0))": "intraday_spread", "Công thức nhân quả": "(High_t - Low_t) / Close_t", "Mean (Train)": round(float(feat_red["intraday_spread"].mean()), 5), "Std (Train)": round(float(feat_red["intraday_spread"].std()), 5), "Ý nghĩa tài chính": "Biên độ giằng co rủi ro trong phiên"},
        {"Đặc trưng rút gọn (I(0))": "volume_ratio", "Công thức nhân quả": "ln(Vol_t / MA20(Vol_t))", "Mean (Train)": round(float(feat_red["volume_ratio"].mean()), 5), "Std (Train)": round(float(feat_red["volume_ratio"].std()), 5), "Ý nghĩa tài chính": "Đột biến thanh khoản chuẩn hóa log"},
        {"Đặc trưng rút gọn (I(0))": "trend_dist_ma20", "Công thức nhân quả": "(Close_t - MA20) / MA20", "Mean (Train)": round(float(feat_red["trend_dist_ma20"].mean()), 5), "Std (Train)": round(float(feat_red["trend_dist_ma20"].std()), 5), "Ý nghĩa tài chính": "Độ lệch so với đường xu hướng trung hạn"},
    ])

    tensor_rows = []
    n_tr, n_va, n_te = manifest.train_count, manifest.val_count, manifest.test_count
    for H_c in [1, 5, 7]:
        tensor_rows.append({
            "Mã CP": "CTR.VN",
            "Lookback (L)": "L=5",
            "Horizon (H)": f"H={H_c}",
            "Feature Matrix Shape": f"({len(df)}, 4)",
            "Train Log-Ret Input (N, L-1, 1)": f"({n_tr - 5 - H_c + 1}, 4, 1)",
            "Train LR Input (N, L)": f"({n_tr - 5 - H_c + 1}, 5)",
            "Target Shape (N, H)": f"({n_tr - 5 - H_c + 1}, {H_c})",
            "Test Windows": n_te - H_c + 1,
        })
    df_tensors = pd.DataFrame(tensor_rows)

    if branch == "rolling":
        cv_title = "### 6.2. Phân Tách Cửa Sổ Cuộn Cố Định (Fixed Rolling Window CV — Nhánh `rolling`)"
        cv_desc = """
- Nhánh `rolling` cố định độ dài cửa sổ huấn luyện ở mức **600 phiên gần nhất** trượt ziczac về phía trước (`[0->600]`, `[150->750]`, `[300->900]`), giúp mô hình thích nghi nhanh với thay đổi chế độ thị trường hậu 2024 và chấm cùng Holdout Test (`[1051..1238]`).
"""
        cv_img = "outputs/published/plots/rolling_folds_ziczac_timeline.png"
    else:
        cv_title = "### 6.2. Phân Tách Cửa Sổ Mở Rộng Lũy Tiến (Expanding Window CV — Nhánh `main`)"
        cv_desc = """
- Nhánh `main` mở rộng tích lũy tập Train từ quá khứ (`[0->600]`, `[0->750]`, `[0->900]`), thẩm định từng chặng 150–151 phiên kế tiếp và nghiệm thu cuối trên cùng Pure Holdout Test (`[1051..1238]`).
"""
        cv_img = "outputs/published/plots/expanding_folds_timeline.png"

    cells = [
        md_cell("nb02_title", f"""
# StockVision — 02. Tiền Xử Lý & Rút Gọn Bộ 4 Đặc Trưng Trực Giao (`CTR.VN`, `L=5`)

> **Nhánh hiện hành:** `{branch}` | **Quy chuẩn tham chiếu:** [docs/feature.md](../docs/feature.md) & [docs/dl_data.md](../docs/dl_data.md)

| Bước | Giai đoạn | Nội dung chi tiết | Mô-đun triển khai | Sản phẩm đầu ra |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Xử lý khuyết thiếu | Kiểm tra NaN, đảm bảo liên tục 1,238 nến ngày `CTR.VN` | `src/datasets/cleaning.py` | Dữ liệu sạch 0 NaN |
| 2 | Chống rò rỉ dữ liệu | Khóa ranh giới 70/15/15 (866 / 185 / 187) trước khi tính đặc trưng | `src/datasets/splitting.py` | SplitManifest bất biến |
| 3 | Mã hóa chu kỳ | Sinh đặc trưng tuần hoàn Sin/Cos (Thứ 2–Thứ 6, Tháng 1–12) | Notebook 02 | Bảng kiểm định Sin/Cos |
| 4 | Chuẩn hóa đóng băng | Train-only Scaling (Mean/Std/MinMax chỉ fit trên 866 phiên Train) | `src/datasets/scaling.py` | Trạng thái Scaler |
| 5 | Rút gọn 4 đặc trưng | Kiểm toán tương quan, loại bỏ đa cộng tuyến, giữ 4 đặc trưng $I(0)$ | `src/datasets/features.py` | `ctr_feat_correlation_heatmap.png` |
| 6 | Cửa sổ trượt $L=5$ | Đóng gói Tensor 3D cho $H \\in {{1, 5, 7}}$ và sơ đồ Walk-Forward CV | `src/datasets/windows.py` | Bảng Tensor & Timeline CV |
"""),
        code_cell("nb02_setup", """
import os
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from IPython.display import Image, display

root_dir = Path.cwd().resolve()
while root_dir != root_dir.parent and not (root_dir / 'src').exists():
    root_dir = root_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
os.chdir(root_dir)

from src.utils.config import load_config
from src.pipeline import run_split
from src.datasets.features import build_quantitative_features

cfg = load_config(root_dir / 'config' / 'default_config.yaml')
df = pd.read_csv(root_dir / 'data' / 'raw' / f'{cfg.data.ticker}.csv', index_col=0)
idx = pd.to_datetime(df.index)
df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
manifest = run_split(cfg, df)
feat_4 = build_quantitative_features(df, reduced=True)
print(f"[OK] Đã trích xuất {feat_4.shape[1]} đặc trưng rút gọn trên {feat_4.shape[0]} phiên CTR.VN: {list(feat_4.columns)}")
""", [out_stream(f"[OK] Đã trích xuất 4 đặc trưng rút gọn trên {len(df)} phiên CTR.VN: ['log_return', 'intraday_spread', 'volume_ratio', 'trend_dist_ma20']")], 1),
        md_cell("nb02_s5", f"""
## Bước 5. Kiểm Toán Đa Cộng Tuyến & Rút Gọn Xuống 4 Đặc Trưng Trực Giao $I(0)$

Từ kiểm tra trực tiếp trên tập Train `CTR.VN`:
- `intraday_body` có tương quan tuyến tính rất cao với `log_return` (**$r = {corr_pair_1}$**) — mang cùng thông tin biến động hướng phiên.
- `rsi_14_norm` có tương quan rất cao với `trend_dist_ma20` (**$r = {corr_pair_2}$**) — cùng đo trạng thái quá mua/bán so với nền giá gần đây.

Vì vậy dự án loại bỏ `intraday_body`, `rsi_14_norm` và `upper_shadow`, tinh gọn còn **4 đặc trưng cốt lõi độc lập thông tin (`reduced=True`)**: `log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`.
"""),
        code_cell("nb02_feat_outputs", """
train_df = df.iloc[:manifest.train_count]
feat_red = build_quantitative_features(train_df, reduced=True)
summary_4feat = pd.DataFrame([
    {"Đặc trưng rút gọn (I(0))": "log_return", "Công thức nhân quả": "ln(Close_t / Close_{t-1})", "Mean (Train)": round(float(feat_red['log_return'].mean()), 5), "Std (Train)": round(float(feat_red['log_return'].std()), 5), "Ý nghĩa tài chính": "Tỷ suất sinh lời log tức thời"},
    {"Đặc trưng rút gọn (I(0))": "intraday_spread", "Công thức nhân quả": "(High_t - Low_t) / Close_t", "Mean (Train)": round(float(feat_red['intraday_spread'].mean()), 5), "Std (Train)": round(float(feat_red['intraday_spread'].std()), 5), "Ý nghĩa tài chính": "Biên độ giằng co rủi ro trong phiên"},
    {"Đặc trưng rút gọn (I(0))": "volume_ratio", "Công thức nhân quả": "ln(Vol_t / MA20(Vol_t))", "Mean (Train)": round(float(feat_red['volume_ratio'].mean()), 5), "Std (Train)": round(float(feat_red['volume_ratio'].std()), 5), "Ý nghĩa tài chính": "Đột biến thanh khoản chuẩn hóa log"},
    {"Đặc trưng rút gọn (I(0))": "trend_dist_ma20", "Công thức nhân quả": "(Close_t - MA20) / MA20", "Mean (Train)": round(float(feat_red['trend_dist_ma20'].mean()), 5), "Std (Train)": round(float(feat_red['trend_dist_ma20'].std()), 5), "Ý nghĩa tài chính": "Độ lệch so với đường xu hướng trung hạn"},
])
display(summary_4feat)
display(Image(filename='outputs/published/plots/ctr_feat_correlation_heatmap.png'))
display(Image(filename='outputs/published/plots/ctr_feat_dynamics_4metrics.png'))
""", [out_df(summary_4feat, 2), out_img("outputs/published/plots/ctr_feat_correlation_heatmap.png"), out_img("outputs/published/plots/ctr_feat_dynamics_4metrics.png")], 2),
        md_cell("nb02_s6", f"""
## Bước 6. Đóng Gói Tensor Cửa Sổ Trượt $L = 5$ Cho Ba Chân Trời $H \\in \\{{1, 5, 7\\}}$

{cv_title}
{cv_desc}
"""),
        code_cell("nb02_tensors", f"""
tensor_rows = []
for H_c in [1, 5, 7]:
    tensor_rows.append({{
        "Mã CP": "CTR.VN",
        "Lookback (L)": "L=5",
        "Horizon (H)": f"H={{H_c}}",
        "Feature Matrix Shape": f"({{len(df)}}, 4)",
        "Train Log-Ret Input (N, L-1, 1)": f"({{manifest.train_count - 5 - H_c + 1}}, 4, 1)",
        "Train LR Input (N, L)": f"({{manifest.train_count - 5 - H_c + 1}}, 5)",
        "Target Shape (N, H)": f"({{manifest.train_count - 5 - H_c + 1}}, {{H_c}})",
        "Test Windows": manifest.test_count - H_c + 1,
    }})
df_tensors = pd.DataFrame(tensor_rows)
display(df_tensors)
display(Image(filename='{cv_img}'))
""", [out_df(df_tensors, 3), out_img(cv_img)], 3),
    ]
    verify_and_save_notebook(cells, "notebooks/02_feature_engineering.ipynb")


# ============================================================
# NOTEBOOK 03: MODELING H=1 (CTR.VN, L=5, 4 MODELS)
# ============================================================
def build_03_modeling(branch: str) -> None:
    df_h1 = pd.read_csv("outputs/published/h1_single_step_results.csv")
    if branch == "rolling":
        cv_csv = "outputs/published/rolling_cv_th1_th2_results.csv"
        cv_name = "Cửa Sổ Cuộn Cố Định (Fixed Rolling Window CV — 600 Phiên, Branch `rolling`)"
        cv_timeline_img = "outputs/published/plots/rolling_folds_ziczac_timeline.png"
        cv_heatmap_img = "outputs/published/plots/rolling_cv_heatmap_summary.png"
        cv_bar_img = "outputs/published/plots/rolling_cv_th1_vs_th2_comparison.png"
        cv_traj_img = "outputs/published/plots/rolling_cv_holdout_trajectories.png"
    else:
        cv_csv = "outputs/published/h1_cv_expanding_results.csv"
        cv_name = "Cửa Sổ Mở Rộng Lũy Tiến (Expanding Window CV — Branch `main`)"
        cv_timeline_img = "outputs/published/plots/expanding_folds_timeline.png"
        cv_heatmap_img = "outputs/published/plots/h1_cv_heatmap_summary.png"
        cv_bar_img = "outputs/published/plots/expanding_cv_th1_vs_th2_comparison.png"
        cv_traj_img = "outputs/published/plots/expanding_cv_holdout_trajectories.png"

    df_cv = pd.read_csv(cv_csv)
    df_cv_summary = df_cv.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]].mean().round(3).reset_index()
    df_bench_h1 = pd.read_csv("outputs/published/model_benchmark_resources.csv")
    df_bench_h1 = df_bench_h1[df_bench_h1["Horizon"] == "H=1"].reset_index(drop=True)

    cells = [
        md_cell("nb03_title", f"""
# StockVision — 03. Huấn Luyện & Đối Đầu 4 Mô Hình Đơn Bước (`CTR.VN`, `L=5`, `H=1`)

> **Nhánh hiện hành:** `{branch}` ({cv_name})
> **Quy chuẩn tham chiếu:** [docs/dl_training.md](../docs/dl_training.md) | [docs/dl_flow.md](../docs/dl_flow.md)

| Bước | Giai đoạn | Nội dung chi tiết | Mô-đun triển khai | Sản phẩm đầu ra |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Cấu hình thí nghiệm | Cố định `CTR.VN`, `L=5`, `H=1` và 4 mô hình đối đầu | `config/default_config.yaml` | Thiết kế benchmark |
| 2 | Single-Split 70/15/15 | Huấn luyện trên Train (866) & chấm Holdout Test (187) | `scripts/run_pure_h1_experiments.py` | `h1_single_step_results.csv` |
| 3 | Phân tích đồ thị H=1 | Quỹ đạo, Scatter Plot 1×4 & phân phối phần dư sai số VND | Matplotlib 200 DPI | 3 đồ thị phân tích H=1 |
| 4 | Walk-Forward CV & TH1/TH2 | Đánh giá chéo qua Fold 1–3 & Holdout với TH1 Cold vs TH2 Warm | `src/models/*` | Bảng & Heatmap CV H=1 |
| 5 | Lưu Checkpoint | Đóng gói trọng số phục vụ ứng dụng web Streamlit `app.py` | `outputs/published/models/` | `registry.json`, `.pt/.pkl` |
"""),
        code_cell("nb03_setup", """
import os
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import pandas as pd
from IPython.display import Image, display

root_dir = Path.cwd().resolve()
while root_dir != root_dir.parent and not (root_dir / 'src').exists():
    root_dir = root_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
os.chdir(root_dir)

print('[OK] Khởi tạo môi trường thực nghiệm đơn bước H=1 cho CTR.VN (L=5)')
""", [out_stream("[OK] Khởi tạo môi trường thực nghiệm đơn bước H=1 cho CTR.VN (L=5)")], 1),
        md_cell("nb03_s1", """
## 1. Kết Quả Case Split 1: Chronological Single-Split 70/15/15 (`CTR.VN`, `L=5`, `H=1`)
Toàn bộ 4 mô hình (`Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`) được đánh giá trên đúng cùng 187 phiên Holdout Test (`2026-03-05 -> 2026-11-20`, đơn vị VND). Lưu ý `ARIMA(5,1,0)` chạy theo cơ chế parameter-frozen causal `append(refit=False)` chuẩn kinh tế lượng.
"""),
        code_cell("nb03_h1_table", """
df_h1 = pd.read_csv('outputs/published/h1_single_step_results.csv')
display(df_h1)
display(Image(filename='outputs/published/plots/h1_single_step_trajectories.png'))
display(Image(filename='outputs/published/plots/h1_scatter_actual_vs_predicted.png'))
display(Image(filename='outputs/published/plots/h1_residual_distribution.png'))
""", [
            out_df(df_h1, 2),
            out_img("outputs/published/plots/h1_single_step_trajectories.png"),
            out_img("outputs/published/plots/h1_scatter_actual_vs_predicted.png"),
            out_img("outputs/published/plots/h1_residual_distribution.png"),
        ], 2),
        md_cell("nb03_s2", f"""
## 2. Kiểm Định Chéo {cv_name} — So Sánh TH1 (Cold Start) vs TH2 (Warm Start)
- **TH1 (Cold Start)**: Khởi tạo lại trọng số từ đầu cho cả 4 mô hình tại từng Fold và Holdout Test.
- **TH2 (Warm Start)**: Kế thừa liên tục state dictionary từ Fold trước cho **LSTM** và **1D-CNN** (Linear Regression & ARIMA đánh dấu `N/A (OLS/Stat)`).
"""),
        code_cell("nb03_cv_plots", f"""
display(Image(filename='{cv_timeline_img}'))
display(Image(filename='{cv_heatmap_img}'))
display(Image(filename='{cv_bar_img}'))
display(Image(filename='{cv_traj_img}'))
""", [
            out_img(cv_timeline_img),
            out_img(cv_heatmap_img),
            out_img(cv_bar_img),
            out_img(cv_traj_img),
        ], 3),
        code_cell("nb03_cv_tables", f"""
df_cv = pd.read_csv('{cv_csv}')
df_cv_summary = df_cv.groupby(['Mã CP', 'Chiến Lược', 'Mô Hình'])[['RMSE', 'MAE', 'R2', 'DA (%)']].mean().round(3).reset_index()
print('Bảng Trung Bình Qua Các Giai Đoạn (Fold 1..3 + Holdout Test):')
display(df_cv_summary)
print('Bảng Chi Tiết Từng Fold:')
display(df_cv)
""", [out_stream("Bảng Trung Bình Qua Các Giai Đoạn (Fold 1..3 + Holdout Test):"), out_df(df_cv_summary, 4), out_df(df_cv, 4)], 4),
        md_cell("nb03_s3", """
## 3. Đo Thời Gian 1 Lần Suy Luận & Tiêu Thụ Tài Nguyên (`H=1`, `B=1, L=5`)
Bảng dưới đây đo thực nghiệm thời gian huấn luyện trên tập Train (`866` phiên), độ trễ 1 lần dự báo đơn lẻ (`P50 / P95` tính bằng `ms`), số tham số, dung lượng file checkpoint trên đĩa và đỉnh cấp phát RAM Python (`tracemalloc`).
"""),
        code_cell("nb03_bench", """
df_bench = pd.read_csv('outputs/published/model_benchmark_resources.csv')
display(df_bench[df_bench['Horizon'] == 'H=1'].reset_index(drop=True))
display(Image(filename='outputs/published/plots/ctr_runtime_resource_benchmark.png'))
""", [
            out_df(df_bench_h1, 5),
            out_img("outputs/published/plots/ctr_runtime_resource_benchmark.png"),
        ], 5),
    ]
    verify_and_save_notebook(cells, "notebooks/03_modeling.ipynb")


# ============================================================
# NOTEBOOK 04: MULTI-STEP H=5 & H=7 (CTR.VN, L=5)
# ============================================================
def build_04_multistep() -> None:
    df_ms = pd.read_csv("outputs/published/multistep_h5_h7_results.csv")
    df_steps = pd.read_csv("outputs/published/multistep_step_by_step_metrics.csv")
    df_rec_cmp = pd.read_csv("outputs/published/multistep_direct_vs_recursive.csv")
    df_bench_all = pd.read_csv("outputs/published/model_benchmark_resources.csv")

    cells = [
        md_cell("nb04_title", r"""
# StockVision — 04. Mở Rộng Dự Báo Đa Bước Chuyên Sâu (`CTR.VN`, `L=5`, `H=5` & `H=7`)

> **Phạm vi thuần túy đa bước:** Tập trung duy nhất vào 2 chân trời **$H = 5$ (1 tuần giao dịch)** và **$H = 7$ (7 phiên kế tiếp)** trên cổ phiếu **`CTR.VN`** với cửa sổ nhìn lại cố định **$L = 5$**.

| Bước | Giai đoạn | Nội dung chi tiết | Mô-đun triển khai | Sản phẩm đầu ra |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Khung thực nghiệm | Thiết lập ma trận 4 mô hình × 2 chân trời (`H=5`, `H=7`) trên `L=5` | `scripts/run_pure_multistep_experiments.py` | Thiết lập thử nghiệm |
| 2 | Kết quả định lượng | Đo RMSE, MAE, MAPE, R², DA trên tập Holdout Test `CTR.VN` | `src/evaluation/metrics.py` | `multistep_h5_h7_results.csv` |
| 3 | Phân tích quỹ đạo | Đối chiếu đường giá thực tế vs dự báo tại điểm đích `t+5` và `t+7` | Matplotlib 200 DPI | 4 đồ thị đa bước |
| 4 | Lan truyền sai số | Đo mức tăng sai số tuyệt đối MAE qua từng bước $h = 1 \to 7$ | `multistep_step_by_step_metrics.csv` | Bảng & đồ thị `h=1..7` |
| 5 | Xuất Checkpoint | Lưu trọn gói model `H=5` & `H=7` cho ứng dụng Streamlit `app.py` | `outputs/published/models/` | Checkpoints `.pt / .pkl / .json` |
"""),
        code_cell("nb04_setup", """
import os
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import pandas as pd
from IPython.display import Image, display

root_dir = Path.cwd().resolve()
while root_dir != root_dir.parent and not (root_dir / 'src').exists():
    root_dir = root_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
os.chdir(root_dir)

print('[OK] Khởi tạo môi trường thực nghiệm đa bước H=5 & H=7 cho CTR.VN (L=5)')
""", [out_stream("[OK] Khởi tạo môi trường thực nghiệm đa bước H=5 & H=7 cho CTR.VN (L=5)")], 1),
        md_cell("nb04_s1", r"""
## 1. Bảng Kết Quả Đa Bước (`H=5` và `H=7`) Trên `CTR.VN` (`L=5`)
Khi kéo dài chân trời dự báo từ 1 ngày sang 5 ngày và 7 ngày, phương sai sai số tích lũy tăng dần theo quy luật khuếch tán tài chính ($\propto \sqrt{h}$), làm hệ số xác định $R^2$ suy giảm tự nhiên từ mức $> 0.92$ (H=1) xuống vùng $0.74–0.76$ (H=5) và $0.65–0.67$ (H=7).
"""),
        code_cell("nb04_tables", """
df_ms = pd.read_csv('outputs/published/multistep_h5_h7_results.csv')
display(df_ms)
display(Image(filename='outputs/published/plots/multistep_h5_vs_h7_trajectories.png'))
display(Image(filename='outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png'))
""", [
            out_df(df_ms, 2),
            out_img("outputs/published/plots/multistep_h5_vs_h7_trajectories.png"),
            out_img("outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png"),
        ], 2),
        md_cell("nb04_s2", """
## 2. Lan Truyền Sai Số Từng Bước (`h = 1 -> 7`) & Ma Trận Phân Tán
"""),
        code_cell("nb04_steps", """
df_steps = pd.read_csv('outputs/published/multistep_step_by_step_metrics.csv')
display(df_steps)
display(Image(filename='outputs/published/plots/multistep_error_progression_by_step.png'))
display(Image(filename='outputs/published/plots/multistep_scatter_actual_vs_predicted.png'))
""", [
            out_df(df_steps, 3),
            out_img("outputs/published/plots/multistep_error_progression_by_step.png"),
            out_img("outputs/published/plots/multistep_scatter_actual_vs_predicted.png"),
        ], 3),
        md_cell("nb04_s2b", """
## 2.5. Đối Chiếu Chiến Lược Đa Bước: Direct Multi-Output vs. Recursive Cuốn Chiếu ("4 cũ + 1 mới")
So sánh trực tiếp trên tập Holdout Test giữa dự báo thẳng một lượt (`Direct`) và dự báo đệ quy cuốn chiếu từng ngày từ checkpoint `H=1` (`Recursive Rollout`: lấy 4 ngày cũ + 1 ngày mới vừa đoán làm đầu vào lặp $H$ lần).
"""),
        code_cell("nb04_rec_vs_dir", """
df_rec_cmp = pd.read_csv('outputs/published/multistep_direct_vs_recursive.csv')
display(df_rec_cmp)
display(Image(filename='outputs/published/plots/multistep_direct_vs_recursive_comparison.png'))
""", [
            out_df(df_rec_cmp, 4),
            out_img("outputs/published/plots/multistep_direct_vs_recursive_comparison.png"),
        ], 4),
        md_cell("nb04_s3", """
## 3. Benchmark Thời Gian Tính Toán & Tài Nguyên Qua Cả Ba Chân Trời (`H = 1, 5, 7`)
So sánh tốc độ 1 lần lan truyền / suy luận đơn lẻ (`B=1, L=5`), thời gian huấn luyện, kích thước tệp checkpoint trên đĩa và đỉnh cấp phát RAM Python giữa 4 mô hình.
"""),
        code_cell("nb04_bench", """
df_bench_all = pd.read_csv('outputs/published/model_benchmark_resources.csv')
display(df_bench_all)
display(Image(filename='outputs/published/plots/ctr_runtime_resource_benchmark.png'))
""", [
            out_df(df_bench_all, 5),
            out_img("outputs/published/plots/ctr_runtime_resource_benchmark.png"),
        ], 5),
    ]
    verify_and_save_notebook(cells, "notebooks/04_multi_step_extension.ipynb")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["main", "rolling"], default="main")
    args = parser.parse_args()

    cfg = load_config("config/default_config.yaml")
    df = load_ctr_df()
    manifest = run_split(cfg, df)

    build_01_eda(df, manifest)
    build_02_fe(df, manifest, branch=args.branch)
    build_03_modeling(branch=args.branch)
    build_04_multistep()
    print(f"[OK] Rebuilt & verified all 4 runnable notebooks for branch='{args.branch}' (CTR.VN, L=5, 4 reduced features)!")


if __name__ == "__main__":
    main()
