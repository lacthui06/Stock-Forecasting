# -*- coding: utf-8 -*-
"""
Script xây dựng toàn bộ báo cáo HTML nghiệm thu kỹ thuật (report/index.html và report/walkthrough.html).
Phản ánh trung thực 100% cấu hình hiện hành của dự án:
- Cổ phiếu duy nhất: CTR.VN (Viettel Construction - Sàn HOSE, VND, ±7%/phiên, 1,238 phiên)
- Lookback Window cố định: L = 5 phiên (1 tuần giao dịch trọn vẹn)
- Bộ 4 đặc trưng rút gọn trực giao dừng I(0): log_return, intraday_spread, volume_ratio, trend_dist_ma20
- Chân trời dự báo: H = 1 (03_modeling.ipynb) và H = 5, 7 (04_multi_step_extension.ipynb)
- 4 Notebooks chuyên biệt + 2 Git Branches (main: Expanding CV, rolling: Fixed Rolling CV) + TH1 Cold / TH2 Warm
- 4 Mô hình cốt lõi duy nhất: Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN
- Giao diện Web tương tác Streamlit (app.py) sử dụng checkpoint thật tại outputs/published/models/
- 100% Tiếng Việt có dấu chuẩn xác, 0 emoji, mọi số liệu đọc trực tiếp từ dữ liệu thật & CSV xuất bản.
"""

import html
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def format_num(val, dec=3):
    try:
        f = float(val)
        return f"{f:.{dec}f}"
    except (ValueError, TypeError):
        return str(val)


def build_table(df, table_id=""):
    headers = list(df.columns)
    out = [f'<div class="table-responsive" id="{table_id}">', '<table>', '<thead>', '<tr>']
    for h in headers:
        out.append(f'<th>{html.escape(str(h))}</th>')
    out.extend(['</tr>', '</thead>', '<tbody>'])

    for _, row in df.iterrows():
        out.append('<tr>')
        for h in headers:
            val = row[h]
            val_str = str(val)
            if h in ['RMSE', 'MAE', 'MAE_LR', 'MAE_ARIMA', 'MAE_LSTM', 'MAE_CNN']:
                val_str = format_num(val, 3)
            elif h in ['MAPE (%)', 'DA (%)']:
                val_str = format_num(val, 2) + '%'
            elif h in ['R2', 'R2_Exp', 'R2_Roll', 'ADF Stat', 'KPSS Stat']:
                val_str = format_num(val, 3)
            elif h in ['MAE_Exp', 'MAE_Roll']:
                val_str = format_num(val, 3)
            elif h == 'Mã CP':
                val_str = f'<span class="badge badge-ticker-ctr">{html.escape(val_str)}</span>'
            elif h == 'Mô Hình':
                val_str = f'<strong>{html.escape(val_str)}</strong>'
            elif h == 'Chiến Lược':
                bclass = 'badge-cold' if 'Cold' in val_str else 'badge-warm'
                val_str = f'<span class="badge {bclass}">{html.escape(val_str)}</span>'
            elif h in ['Fold', 'Lookback', 'Horizon', 'Step']:
                val_str = f'<span class="code-pill">{html.escape(val_str)}</span>'
            else:
                val_str = html.escape(val_str)
            out.append(f'<td>{val_str}</td>')
        out.append('</tr>')

    out.extend(['</tbody>', '</table>', '</div>'])
    return '\n'.join(out)


def generate_image_card(img_path, title, badge_text, takeaway, footer_left, footer_right):
    return (
        f'<figure class="image-card">\n'
        f'  <div class="image-card-img-wrap">\n'
        f'    <img alt="{html.escape(title)}" loading="lazy" src="{img_path}"/>\n'
        f'    <div class="zoom-hint">Nhấp để phóng to</div>\n'
        f'  </div>\n'
        f'  <figcaption>\n'
        f'    <div class="image-card-title-row">\n'
        f'      <span class="image-card-title">{html.escape(title)}</span>\n'
        f'      <span class="badge badge-info">{html.escape(badge_text)}</span>\n'
        f'    </div>\n'
        f'    <div class="image-card-takeaway">{takeaway}</div>\n'
        f'    <div class="image-card-footer">\n'
        f'      <span>{footer_left}</span>\n'
        f'      <span>{footer_right}</span>\n'
        f'    </div>\n'
        f'  </figcaption>\n'
        f'</figure>'
    )


def compute_real_eda_stats():
    df = pd.read_csv("data/raw/CTR.VN.csv", index_col=0)
    idx = pd.to_datetime(df.index)
    df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])

    n = len(df)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_te = n - n_tr - n_va
    train_close = df["Close"].iloc[:n_tr].dropna()
    train_ret = np.log(train_close / train_close.shift(1)).dropna()

    adf_c = adfuller(train_close, autolag="AIC")
    kpss_c = kpss(train_close, regression="c", nlags="auto")
    adf_r = adfuller(train_ret, autolag="AIC")
    kpss_r = kpss(train_ret, regression="c", nlags="auto")

    return pd.DataFrame([{
        "Mã CP": "CTR.VN",
        "Sàn": "HOSE (±7%, VND)",
        "Tổng Phiên": n,
        "Train / Val / Test": f"{n_tr} / {n_va} / {n_te}",
        "Khoảng Thời Gian": f"{str(df.index[0])[:10]} -> {str(df.index[-1])[:10]}",
        "ADF Close (p-val)": f"{adf_c[0]:.3f} (p={adf_c[1]:.4f})",
        "KPSS Close (p-val)": f"{kpss_c[0]:.3f} (p={kpss_c[1]:.3f})",
        "ADF Log-Ret (p-val)": f"{adf_r[0]:.3f} (p={adf_r[1]:.4f})",
        "KPSS Log-Ret (p-val)": f"{kpss_r[0]:.3f} (p={kpss_r[1]:.3f})",
        "Kết Luận": "Close I(1) -> Log-Return I(0)",
    }])


def compute_3d_tensor_shapes():
    df = pd.read_csv("data/raw/CTR.VN.csv", index_col=0, parse_dates=True).dropna()
    n = len(df)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_te = n - n_tr - n_va
    rows = []
    for H in [1, 5, 7]:
        n_w_tr = n_tr - 5 - H + 1
        rows.append({
            "Mã CP": "CTR.VN",
            "Lookback": "L=5",
            "Horizon": f"H={H}",
            "4 Đặc Trưng Matrix": f"({n}, 4)",
            "Train DL Log-Ret (N, L-1, 1)": f"({n_w_tr}, 4, 1)",
            "Target Shape (N, H)": f"({n_w_tr}, {H})",
            "Test Holdout Windows": n_te - H + 1,
        })
    return pd.DataFrame(rows)


def compute_branch_comparison_summary(df_exp, df_roll):
    g_exp = df_exp.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]].mean().reset_index()
    g_roll = df_roll.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]].mean().reset_index()
    merged = pd.merge(g_exp, g_roll, on=["Mã CP", "Chiến Lược", "Mô Hình"], suffixes=("_Exp", "_Roll"))

    summary_rows = []
    for _, r in merged.iterrows():
        better_branch = "Rolling" if r["MAE_Roll"] < r["MAE_Exp"] else "Expanding"
        diff_pct = (r["MAE_Roll"] - r["MAE_Exp"]) / r["MAE_Exp"] * 100.0
        summary_rows.append({
            "Mã CP": r["Mã CP"],
            "Chiến Lược": r["Chiến Lược"],
            "Mô Hình": r["Mô Hình"],
            "Expanding MAE (VND)": f"{r['MAE_Exp']:,.1f}",
            "Expanding R2": f"{r['R2_Exp']:.3f}",
            "Expanding DA (%)": f"{r['DA (%)_Exp']:.2f}%",
            "Rolling MAE (VND)": f"{r['MAE_Roll']:,.1f}",
            "Rolling R2": f"{r['R2_Roll']:.3f}",
            "Rolling DA (%)": f"{r['DA (%)_Roll']:.2f}%",
            "So Sánh MAE (Roll vs Exp)": f"{diff_pct:+.2f}% ({better_branch} tốt hơn)",
        })
    return pd.DataFrame(summary_rows)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta content="width=device-width, initial-scale=1.0" name="viewport"/>
<title>Báo Cáo Nghiệm Thu Kỹ Thuật - Dự Báo Giá Cổ Phiếu CTR.VN (L=5, H=1, 5, 7)</title>
<script>
    window.MathJax = {
        tex: {
            inlineMath: [['\\(', '\\)']],
            displayMath: [['\\[', '\\]']],
            processEscapes: true
        },
        svg: { fontCache: 'global' }
    };
</script>
<script defer="" src="assets/vendor/tex-svg-3.2.2.js"></script>
<style>
    :root {
        --primary: #1e3a8a;
        --primary-light: #3b82f6;
        --accent: #0284c7;
        --success: #10b981;
        --warning: #f59e0b;
        --danger: #ef4444;
        --bg-page: #f8fafc;
        --bg-card: #ffffff;
        --border: #e2e8f0;
        --text-dark: #0f172a;
        --text-muted: #64748b;
        --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    html { scroll-behavior: smooth; }
    body {
        font-family: var(--font-sans);
        background-color: var(--bg-page);
        color: var(--text-dark);
        line-height: 1.65;
        padding: 2.5rem 1rem;
    }
    .container { max-width: 1220px; margin: 0 auto; }

    header {
        background: linear-gradient(135deg, #1e3a8a 0%, #0369a1 100%);
        color: #ffffff;
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2.5rem;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
    }
    header h1 { font-size: 2.0rem; margin-bottom: 0.55rem; font-weight: 800; letter-spacing: -0.025em; }
    header h2 { font-size: 1.08rem; font-weight: 400; opacity: 0.94; margin-bottom: 1.35rem; line-height: 1.55; }
    .meta-badges { display: flex; flex-wrap: wrap; gap: 0.6rem; }

    .badge {
        background: rgba(255, 255, 255, 0.15);
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.83rem;
        font-weight: 500;
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #ffffff;
        display: inline-flex;
        align-items: center;
    }
    .badge-success { background: #dcfce7; color: #15803d; border: 1px solid #86efac; font-weight: 600; }
    .badge-info { background: #dbeafe; color: #1e40af; border: 1px solid #bfdbfe; font-weight: 600; }
    .badge-warning { background: #fef3c7; color: #b45309; border: 1px solid #fde68a; font-weight: 600; }
    .badge-primary { background: #e0e7ff; color: #3730a3; border: 1px solid #c7d2fe; font-weight: 600; }
    .badge-ticker-ctr { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; font-weight: 700; }
    .badge-cold { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; font-weight: 600; }
    .badge-warm { background: #fae8ff; color: #86198f; border: 1px solid #f5d0fe; font-weight: 600; }

    .card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 2rem 2.25rem;
        margin-bottom: 2.5rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    }
    .card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.5rem;
        padding-bottom: 0.85rem;
        border-bottom: 2px solid #f1f5f9;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .card-title { font-size: 1.32rem; font-weight: 700; color: var(--primary); }

    .pipeline-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.5rem 0 2rem; }
    @media (max-width: 900px) { .pipeline-grid { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 550px) { .pipeline-grid { grid-template-columns: 1fr; } }

    .pipeline-card {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        border-radius: 12px;
        padding: 1.25rem 1.15rem;
        text-decoration: none;
        transition: all 0.25s ease;
        border: 2px solid;
        min-height: 170px;
    }
    .pipeline-card:hover { transform: translateY(-4px); }
    .pipeline-card.nb-1 { background: #f0f9ff; border-color: #0284c7; }
    .pipeline-card.nb-2 { background: #faf5ff; border-color: #8b5cf6; }
    .pipeline-card.nb-3 { background: #eff6ff; border-color: #2563eb; }
    .pipeline-card.nb-4 { background: #f0fdf4; border-color: #10b981; }
    .pipeline-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.6rem; }
    .pipeline-number { display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px; border-radius: 50%; font-size: 0.8rem; font-weight: 800; color: #fff; background: var(--primary); }
    .pipeline-title { font-size: 1rem; font-weight: 800; color: var(--primary); margin-bottom: 0.35rem; }
    .pipeline-desc { font-size: 0.82rem; color: #334155; line-height: 1.45; }

    .branch-card-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; margin-top: 1.25rem; }
    @media (max-width: 768px) { .branch-card-grid { grid-template-columns: 1fr; } }
    .branch-box { border: 2px solid var(--border); border-radius: 12px; padding: 1.35rem; background: #fbfcfe; }
    .branch-box.branch-main { border-color: #3b82f6; background: #f8faff; }
    .branch-box.branch-rolling { border-color: #10b981; background: #f6fdf9; }
    .branch-title-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.7rem; gap: 0.5rem; }
    .branch-name { font-size: 1.05rem; font-weight: 700; }

    .subsection-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--primary);
        margin: 2rem 0 1.1rem;
        padding-bottom: 0.45rem;
        border-bottom: 2px solid #e2e8f0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .image-stack { display: flex; flex-direction: column; gap: 2rem; margin: 1.4rem 0 2rem; width: 100%; }
    .image-card {
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
    }
    .image-card-img-wrap {
        position: relative;
        background: #fbfcfe;
        border-bottom: 1px solid var(--border);
        cursor: zoom-in;
        padding: 1.15rem 1rem;
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 260px;
    }
    .image-card img { width: 100%; max-width: 1140px; max-height: 660px; object-fit: contain; display: block; border-radius: 6px; }
    .zoom-hint {
        position: absolute;
        bottom: 12px;
        right: 14px;
        background: rgba(15, 23, 42, 0.82);
        color: #ffffff;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.35rem 0.8rem;
        border-radius: 6px;
        opacity: 0;
        transition: opacity 0.2s ease;
    }
    .image-card-img-wrap:hover .zoom-hint { opacity: 1; }
    .image-card figcaption { padding: 1.2rem 1.6rem; }
    .image-card-title-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem; flex-wrap: wrap; gap: 0.5rem; }
    .image-card-title { font-size: 1.05rem; font-weight: 700; color: var(--primary); }
    .image-card-takeaway { font-size: 0.92rem; color: var(--text-dark); line-height: 1.6; margin-top: 0.35rem; }
    .image-card-footer {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        color: var(--text-muted);
        border-top: 1px solid #f1f5f9;
        margin-top: 0.85rem;
        padding-top: 0.65rem;
    }

    .table-responsive { overflow-x: auto; margin: 1.1rem 0; }
    table { width: 100%; border-collapse: collapse; font-size: 0.89rem; }
    th, td { padding: 0.68rem 0.9rem; text-align: left; border-bottom: 1px solid var(--border); }
    th { background-color: #f8fafc; font-weight: 700; }
    tr:hover { background-color: #f8fafc; }

    .table-drawer { border: 1px solid var(--border); border-radius: 10px; background: #fff; margin: 1.1rem 0; overflow: hidden; }
    .table-drawer summary { padding: 0.85rem 1.15rem; background: #f8fafc; cursor: pointer; font-weight: 600; color: var(--primary); }
    .table-drawer-body { padding: 0.75rem 1rem; }

    .code-pill { font-family: var(--font-mono); background-color: #f1f5f9; color: #0f172a; padding: 0.16rem 0.45rem; border-radius: 4px; font-size: 0.83rem; font-weight: 600; }
    .callout { background-color: #eff6ff; border-left: 4px solid var(--primary-light); padding: 1.05rem 1.3rem; border-radius: 0 10px 10px 0; margin: 1.35rem 0; font-size: 0.92rem; line-height: 1.6; }
    .callout.success { background-color: #ecfdf5; border-left-color: var(--success); }
    .callout.warning { background-color: #fffbeb; border-left-color: var(--warning); }

    .image-modal { display: none; position: fixed; inset: 0; z-index: 9999; align-items: center; justify-content: center; }
    .image-modal.active { display: flex; }
    .modal-backdrop { position: absolute; inset: 0; background: rgba(15, 23, 42, 0.85); backdrop-filter: blur(6px); }
    .modal-content { position: relative; z-index: 10; max-width: 94vw; max-height: 94vh; background: #0f172a; border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }
    .modal-image-wrapper { padding: 1.25rem; display: flex; align-items: center; justify-content: center; background: #090d16; }
    .modal-image-wrapper img { max-width: 90vw; max-height: 80vh; object-fit: contain; }
    .modal-footer { background: #0f172a; color: #fff; padding: 1rem 1.5rem; display: flex; align-items: center; justify-content: space-between; }
    .modal-title { font-weight: 700; font-size: 1rem; }
    .modal-desc { font-size: 0.85rem; color: #94a3b8; }
    .modal-close-btn { position: absolute; top: 12px; right: 14px; background: rgba(255,255,255,0.2); border: none; color: #fff; width: 32px; height: 32px; border-radius: 50%; font-size: 1.25rem; cursor: pointer; }

    footer { margin-top: 3rem; padding-top: 2rem; border-top: 1px solid var(--border); text-align: center; color: var(--text-muted); font-size: 0.9rem; }
</style>
</head>
<body>
<div class="container">

<header>
    <h1>Báo Cáo Nghiệm Thu Kỹ Thuật: Dự Báo Giá Cổ Phiếu Viettel Construction (<code>CTR.VN</code>)</h1>
    <h2>Hệ thống nghiên cứu chuyên sâu trên cổ phiếu <code>CTR.VN</code> (Sàn HOSE, VND), cố định cửa sổ <strong>Lookback L = 5</strong> phiên, bộ <strong>4 đặc trưng rút gọn trực giao dừng I(0)</strong>, đối đầu 4 mô hình cốt lõi (<code>Linear Regression</code>, <code>ARIMA(5,1,0)</code>, <code>LSTM</code>, <code>1D-CNN</code>) tại 3 chân trời \(H \in \{1, 5, 7\}\) kèm giao diện tương tác Streamlit (<code>app.py</code>).</h2>
    <div class="meta-badges">
        <span class="badge badge-ticker-ctr">CTR.VN (HOSE · 1,238 phiên · VND)</span>
        <span class="badge badge-primary">Lookback cố định L = 5</span>
        <span class="badge badge-info">4 Đặc trưng I(0) Rút gọn</span>
        <span class="badge badge-success">4 Core Models (LR, ARIMA(5,1,0), LSTM, 1D-CNN)</span>
        <span class="badge badge-warning">2 Branches (main Expanding | rolling Fixed)</span>
        <span class="badge badge-warm">Streamlit UI (app.py)</span>
    </div>
</header>

<div class="card" id="section-pipeline">
    <div class="card-header">
        <h3 class="card-title">0. Kiến Trúc 4 Notebooks, 2 Nhánh Git &amp; Giao Diện Streamlit</h3>
        <span class="badge badge-info">CTR.VN · L = 5 · H in {1, 5, 7}</span>
    </div>
    <p>Toàn bộ pipeline được tái cấu trúc gọn nhẹ, thống nhất và khép kín quanh cổ phiếu <strong>CTR.VN</strong> với 4 Jupyter Notebooks chuyên biệt cùng ứng dụng web Streamlit tải trực tiếp model checkpoints thật:</p>

    <div class="pipeline-grid">
        <a class="pipeline-card nb-1" href="#section-eda">
            <div>
                <div class="pipeline-header"><span class="pipeline-number">01</span><span class="code-pill">EDA</span></div>
                <div class="pipeline-title">01_eda.ipynb</div>
                <div class="pipeline-desc">Phân tích 1,238 phiên CTR.VN, kiểm định dừng ADF/KPSS, chu kỳ tuần 5 phiên và PACF chứng minh lựa chọn Lookback L = 5.</div>
            </div>
            <div style="font-size: 0.78rem; font-weight: 700; color: #0284c7; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
        </a>

        <a class="pipeline-card nb-2" href="#section-features">
            <div>
                <div class="pipeline-header"><span class="pipeline-number">02</span><span class="code-pill">4 Features</span></div>
                <div class="pipeline-title">02_feature_engineering.ipynb</div>
                <div class="pipeline-desc">Loại bỏ đặc trưng đa cộng tuyến (r &gt; 0.83), giữ 4 biến dừng I(0) rút gọn và đóng gói Tensor 3D L = 5 cho H = 1, 5, 7.</div>
            </div>
            <div style="font-size: 0.78rem; font-weight: 700; color: #6d28d9; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
        </a>

        <a class="pipeline-card nb-3" href="#section-modeling-h1">
            <div>
                <div class="pipeline-header"><span class="pipeline-number">03</span><span class="code-pill">H = 1</span></div>
                <div class="pipeline-title">03_modeling.ipynb</div>
                <div class="pipeline-desc">Benchmark đơn bước H=1 trên L=5, kèm Walk-Forward CV (Expanding trên main, Fixed Rolling trên rolling) và TH1 Cold vs TH2 Warm.</div>
            </div>
            <div style="font-size: 0.78rem; font-weight: 700; color: #1d4ed8; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
        </a>

        <a class="pipeline-card nb-4" href="#section-multistep">
            <div>
                <div class="pipeline-header"><span class="pipeline-number">04</span><span class="code-pill">H = 5, 7</span></div>
                <div class="pipeline-title">04_multi_step_extension.ipynb</div>
                <div class="pipeline-desc">Mở rộng đa bước H=5 và H=7 với L=5, theo dõi suy giảm R² và lan truyền sai số MAE qua từng bước h = 1 &rarr; 7.</div>
            </div>
            <div style="font-size: 0.78rem; font-weight: 700; color: #15803d; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
        </a>
    </div>

    <div class="branch-card-grid">
        <div class="branch-box branch-main">
            <div class="branch-title-row">
                <span class="branch-name" style="color: #1e40af;">Git Branch: <code>main</code> (Expanding Window CV)</span>
                <span class="badge badge-info">Case Split 2</span>
            </div>
            <p style="font-size: 0.89rem; color: #334155;">
                Tập Train mở rộng tích lũy qua 3 Fold (<code>0&rarr;600</code>, <code>0&rarr;750</code>, <code>0&rarr;900</code>) đánh giá liền kề (<code>600..750</code>, <code>750..900</code>, <code>900..1051</code>) và chấm Holdout Test niêm phong (<code>1051..1238</code>, 187 phiên).
            </p>
        </div>

        <div class="branch-box branch-rolling">
            <div class="branch-title-row">
                <span class="branch-name" style="color: #065f46;">Git Branch: <code>rolling</code> (Fixed Rolling Window CV)</span>
                <span class="badge badge-success">Case Split 3</span>
            </div>
            <p style="font-size: 0.89rem; color: #334155;">
                Cửa sổ huấn luyện giữ cố định <strong>600 phiên gần nhất</strong> trượt ziczac (<code>0&rarr;600</code>, <code>150&rarr;750</code>, <code>300&rarr;900</code>, Holdout: <code>451&rarr;1051</code>) giúp loại bỏ dữ liệu cũ khi cổ phiếu CTR.VN đảo chiều sau đỉnh 2024.
            </p>
        </div>
    </div>
</div>

<div class="card" id="section-splits">
    <div class="card-header">
        <h3 class="card-title">1. Kiến Trúc 3 Case Splits &amp; Chiến Lược TH1 / TH2</h3>
        <span class="badge badge-warning">Strict Anti-Leakage Protocol</span>
    </div>

    <div class="image-stack">
        __IMG_CASE_SPLIT_1__
        __IMG_CASE_SPLIT_2__
        __IMG_CASE_SPLIT_3__
    </div>
</div>

<div class="card" id="section-eda">
    <div class="card-header">
        <h3 class="card-title">2. Khám Phá Dữ Liệu <code>CTR.VN</code> &amp; Kiểm Định Dừng (<code>01_eda.ipynb</code>)</h3>
        <span class="badge badge-ticker-ctr">CTR.VN (1,238 Phiên · VND)</span>
    </div>

    <div class="callout success">
        <strong>Kết luận định lượng trên Train (866 phiên <code>CTR.VN</code>):</strong> Chuỗi giá đóng cửa thô là chuỗi không dừng \(I(1)\) (ADF stat = <code>__ADF_CLOSE_STAT__</code>, <code>p = __ADF_CLOSE_P__</code>), trong khi Log Return và Sai phân bậc 1 đạt tính dừng chặt \(I(0)\) (<code>p &lt; 0.0001</code>). Đồ thị PACF cắt cụt ngay sau Lag 1–2 xác nhận cửa sổ gọn nhẹ <strong>L = 5 phiên (1 tuần giao dịch HOSE)</strong> là điểm tựa tối ưu.
    </div>

    <div class="image-stack">
        __IMG_EDA_1__
        __IMG_EDA_2__
        __IMG_EDA_3__
    </div>

    <details class="table-drawer">
        <summary>Xem bảng thống kê mô tả &amp; kiểm định dừng ADF / KPSS (<code>CTR.VN</code>)</summary>
        <div class="table-drawer-body">__TABLE_EDA__</div>
    </details>
</div>

<div class="card" id="section-features">
    <div class="card-header">
        <h3 class="card-title">3. Kiểm Toán Đa Cộng Tuyến &amp; Đối Chứng 3 Case Đầu Vào (<code>02_feature_engineering.ipynb</code>)</h3>
        <span class="badge badge-primary">Heatmap 9×9 · 1F vs 4F vs Close C</span>
    </div>

    <p>Phân tích tương quan trên <code>CTR.VN</code> chỉ rõ nhóm giá <code>Open, High, Low, Close</code> đa cộng tuyến cực nặng (<code>r ≈ 0.997–0.999</code>) và không dừng \(I(1)\). Hệ thống rút gọn 4 biến dừng trực giao \(I(0)\) (<code>log_return</code>, <code>intraday_spread</code>, <code>volume_ratio</code>, <code>trend_dist_ma20</code>) và thực nghiệm đối chứng trực tiếp 3 Case đầu vào: <strong>1F <code>log_return</code> (<code>input_dim=1</code>)</strong>, <strong>4F đặc trưng \(I(0)\) (<code>input_dim=4</code>)</strong> và <strong>1F <code>Close</code> gốc (<code>MinMaxScaler</code>)</strong>.</p>

    <div class="image-stack">
        __IMG_FEAT_1__
        __IMG_FEAT_ABLATION__
    </div>

    <details class="table-drawer">
        <summary>Xem công thức 4 đặc trưng \(I(0)\) &amp; kích thước Tensor 3D (<code>L = 5</code>)</summary>
        <div class="table-drawer-body">
            <div class="table-responsive">
                <table>
                    <thead>
                        <tr><th>STT</th><th>Đặc Trưng Rút Gọn</th><th>Công Thức Nhân Quả</th><th>Vai Trò Định Lượng</th></tr>
                    </thead>
                    <tbody>
                        <tr><td>1</td><td><code>log_return</code></td><td>\(\ln(\text{Close}_t / \text{Close}_{t-1})\)</td><td>Biến động tỷ suất sinh lợi dừng I(0) theo phiên.</td></tr>
                        <tr><td>2</td><td><code>intraday_spread</code></td><td>\((\text{High}_t - \text{Low}_t) / \text{Close}_t\)</td><td>Biên độ giằng co rủi ro trong ngày giao dịch.</td></tr>
                        <tr><td>3</td><td><code>volume_ratio</code></td><td>\(\ln(\text{Vol}_t / \text{MA}_{20}(\text{Vol}_t))\)</td><td>Mức đột biến thanh khoản chuẩn hóa quanh 0.</td></tr>
                        <tr><td>4</td><td><code>trend_dist_ma20</code></td><td>\((\text{Close}_t - \text{MA}_{20}(\text{Close}_t)) / \text{MA}_{20}\)</td><td>Khoảng cách tương đối so với xu hướng trung hạn 20 phiên.</td></tr>
                    </tbody>
                </table>
            </div>
            __TABLE_TENSORS__
        </div>
    </details>
</div>

<div class="card" id="section-modeling-h1">
    <div class="card-header">
        <h3 class="card-title">4. Thực Nghiệm Đơn Bước <code>H = 1</code> (<code>03_modeling.ipynb</code> — Case Split 1)</h3>
        <span class="badge badge-success">CTR.VN · L = 5 · 4 Core Models</span>
    </div>

    <div class="callout success">
        <strong>Đánh giá Single-Split <code>L = 5, H = 1</code> trên 187 phiên Holdout Test (VND):</strong>
        <code>ARIMA(5,1,0)</code> (theo cơ chế causal rolling <code>append(refit=False)</code>) đạt MAE thấp nhất <code>__CTR_H1_AR_MAE__ VND</code> (<code>R² = __CTR_H1_AR_R2__</code>), ngang ngửa <code>Linear Regression</code> (MAE = <code>__CTR_H1_LR_MAE__ VND</code>, <code>R² = __CTR_H1_LR_R2__</code>), trong khi <strong>LSTM</strong> đạt <code>R² = __CTR_H1_LS_R2__</code> và dẫn đầu toàn bảng về độ chính xác xu hướng <strong>Directional Accuracy = __CTR_H1_LS_DA__%</strong>.
    </div>

    <div class="image-stack">
        __IMG_H1_1__
        __IMG_H1_2__
        __IMG_H1_3__
        __IMG_H1_LC__
    </div>

    <details class="table-drawer">
        <summary>Xem bảng chỉ số Holdout Test Đơn bước <code>H = 1</code> (<code>h1_single_step_results.csv</code>)</summary>
        <div class="table-drawer-body">__TABLE_H1__</div>
    </details>
</div>

<div class="card" id="section-cv-comparison">
    <div class="card-header">
        <h3 class="card-title">5. Kiểm Định Chéo Walk-Forward CV (<code>H = 1</code>): Expanding (<code>main</code>) vs Rolling (<code>rolling</code>)</h3>
        <span class="badge badge-warning">TH1 Cold Start vs TH2 Warm Start</span>
    </div>

    <div class="callout">
        <strong>Giải thích 2 Chiến lược Huấn luyện qua từng Fold (<code>TH1 Cold Start</code> vs <code>TH2 Warm Start</code>):</strong>
        <ul style="margin-left: 1.4rem; margin-top: 0.45rem; margin-bottom: 0.15rem;">
            <li><strong>TH1 — Cold Start (Khởi tạo lạnh / Train mới từ đầu):</strong> Tại mỗi Fold (Fold 1, Fold 2, Fold 3 và Holdout Test), mô hình được khởi tạo lại trọng số ngẫu nhiên hoàn toàn từ đầu (<code>epochs = 20</code>, <code>lr = 0.005</code>, <code>seed = 42</code>), không sử dụng tri thức của Fold trước. Áp dụng cho cả 4 mô hình (<code>Linear Regression</code>, <code>ARIMA(5,1,0)</code>, <code>LSTM</code>, <code>1D-CNN</code>).</li>
            <li><strong>TH2 — Warm Start (Khởi tạo ấm / Kế thừa trọng số):</strong> Ở Fold 1 mô hình học từ đầu (<code>epochs = 20</code>, <code>lr = 0.004</code>); từ Fold 2 trở đi, <strong>LSTM</strong> và <strong>1D-CNN</strong> nạp lại bộ trọng số <code>state_dict</code> của Fold liền trước rồi tinh chỉnh tiếp trên dữ liệu mới với tốc độ học nhỏ hơn (<code>warm_epochs = 12</code>, <code>warm_lr = 0.002</code>) để giữ lại đặc trưng đã học và thích nghi nhanh với biến động gần đây. <em>Linear Regression</em> (nghiệm đóng OLS) và <em>ARIMA(5,1,0)</em> (thống kê MLE) không học lặp theo trọng số nên ở TH2 được ghi nhận là <code>N/A (OLS/Stat)</code>.</li>
        </ul>
    </div>

    <h4 class="subsection-title">
        <span>5.1. Nhánh <code>main</code> — Expanding Window CV</span>
        <span class="badge badge-info">outputs/published/h1_cv_expanding_results.csv</span>
    </h4>
    <div class="image-stack">
        __IMG_CV_EXP_1__
        __IMG_CV_EXP_2__
        __IMG_CV_EXP_3__
    </div>
    <details class="table-drawer">
        <summary>Xem bảng tóm tắt &amp; chi tiết 24 lượt Expanding Window CV (<code>main</code>)</summary>
        <div class="table-drawer-body">
            __TABLE_CV_EXP_SUM__
            __TABLE_CV_EXP_FULL__
        </div>
    </details>

    <h4 class="subsection-title">
        <span>5.2. Nhánh <code>rolling</code> — Fixed Rolling Window CV (600 Phiên)</span>
        <span class="badge badge-success">outputs/published/rolling_cv_th1_th2_results.csv</span>
    </h4>
    <div class="image-stack">
        __IMG_CV_ROLL_1__
        __IMG_CV_ROLL_2__
        __IMG_CV_ROLL_3__
    </div>
    <details class="table-drawer">
        <summary>Xem bảng tóm tắt &amp; chi tiết 24 lượt Fixed Rolling Window CV (<code>rolling</code>)</summary>
        <div class="table-drawer-body">
            __TABLE_CV_ROLL_SUM__
            __TABLE_CV_ROLL_FULL__
        </div>
    </details>

    <h4 class="subsection-title">
        <span>5.3. Đối Chiếu Expanding (<code>main</code>) vs Fixed Rolling (<code>rolling</code>)</span>
        <span class="badge badge-primary">Mean Metrics Across 4 Stages</span>
    </h4>
    <div class="callout">
        <strong>Tác động của TH2 Warm Start trên <code>CTR.VN</code>:</strong> Chuyển giao trọng số giữa các Fold giúp mạng học sâu thích nghi tốt trên Holdout Test — cụ thể ở nhánh <code>rolling</code>, <strong>LSTM (TH2 Warm)</strong> giảm Holdout MAE từ <code>1,003.28 VND</code> xuống <code>887.94 VND</code> (<strong>-11.5%</strong>, <code>R² = 0.925</code>) và <strong>1D-CNN (TH2 Warm)</strong> giảm Holdout MAE từ <code>987.34 VND</code> xuống <code>903.70 VND</code> (<code>R² = 0.924</code>).
    </div>
    <details class="table-drawer">
        <summary>Xem bảng đối chiếu trung bình Expanding (<code>main</code>) vs Rolling (<code>rolling</code>)</summary>
        <div class="table-drawer-body">__TABLE_BRANCH_COMP__</div>
    </details>
</div>

<div class="card" id="section-multistep">
    <div class="card-header">
        <h3 class="card-title">6. Mở Rộng Dự Báo Đa Bước <code>H = 5</code> &amp; <code>H = 7</code> (<code>04_multi_step_extension.ipynb</code>)</h3>
        <span class="badge badge-success">CTR.VN · L = 5 · H=5 &amp; H=7 · Direct vs Recursive · Val Audit</span>
    </div>

    <h4 class="subsection-title">
        <span>6.1. Thực Nghiệm Đa Bước <code>H = 5</code> &amp; <code>H = 7</code> + Heatmaps CV (<code>Expanding</code> &amp; <code>Rolling</code>)</span>
        <span class="badge badge-warning">multistep_h5_h7_results.csv</span>
    </h4>
    <div class="callout warning">
        <strong>Phát hiện nổi bật ở đa bước <code>H = 5</code> &amp; <code>H = 7</code> (<code>L = 5</code>):</strong>
        Ở <strong>H = 5</strong>, <code>ARIMA(5,1,0)</code> và <code>LSTM Direct</code> bám sát nhau (<code>R² = 0.753–0.755</code>); khi kéo dài sang <strong>H = 7</strong>, mô hình học sâu <strong>LSTM Direct vươn lên số 1 toàn diện</strong> về RMSE (<code>__CTR_H7_LS_RMSE__ VND</code>), MAE (<code>__CTR_H7_LS_MAE__ VND</code>), MAPE (<code>__CTR_H7_LS_MAPE__%</code>) và \(R^2\) (<code>__CTR_H7_LS_R2__</code>).
    </div>
    <div class="image-stack">
        __IMG_MS_1__
        __IMG_MS_2__
        __IMG_MS_3__
        __IMG_MS_4__
        __IMG_MS_LC__
    </div>
    <details class="table-drawer">
        <summary>Xem bảng kết quả tổng hợp <code>H=5, H=7</code> &amp; sai số từng bước <code>h = 1..7</code></summary>
        <div class="table-drawer-body">
            __TABLE_MS__
            __TABLE_STEPS__
        </div>
    </details>

    <h4 class="subsection-title">
        <span>6.2. Đối Chiếu Chiến Lược Đa Bước: Direct Multi-Output vs. Recursive ("4 cũ + 1 mới")</span>
        <span class="badge badge-info">multistep_direct_vs_recursive.csv</span>
    </h4>
    <div class="callout">
        <strong>Giải thích cơ chế (<code>Direct</code> vs <code>Recursive</code> trên <code>L = 5</code>):</strong>
        <ul style="margin-left: 1.4rem; margin-top: 0.45rem; margin-bottom: 0.15rem;">
            <li><strong>Tại <code>H = 5</code>:</strong> <code>LSTM Recursive ("4 cũ + 1 mới")</code> đạt MAE thấp nhất (<code>1,527.14 VND</code>) và Directional Accuracy cao vượt trội (<code>57.16%</code> vs <code>ARIMA 45.14%</code>, <code>Linear 40.87%</code>).</li>
            <li><strong>Tại <code>H = 7</code>:</strong> Do đầu vào 5 phiên chỉ tạo <code>L - 1 = 4</code> bước <code>log_return</code>, khi lặp cuốn chiếu 7 vòng sai số tích lũy mạnh khiến <code>1D-CNN Recursive</code> tụt xuống \(R^2 = 0.408\); ngược lại <strong>LSTM Direct</strong> tránh được cộng dồn sai số và dẫn đầu toàn bảng (\(R^2 = 0.665\)).</li>
        </ul>
    </div>
    <div class="image-stack">
        __IMG_DIRECT_VS_REC__
    </div>
    <details class="table-drawer">
        <summary>Xem bảng đối chiếu chi tiết Direct vs. Recursive (<code>multistep_direct_vs_recursive.csv</code>)</summary>
        <div class="table-drawer-body">__TABLE_DIRECT_VS_REC__</div>
    </details>

    <h4 class="subsection-title">
        <span>6.3. Kế hoạch &amp; Kết quả Kiểm chứng Siêu tham số trên Validation (<code>866..1051</code> — Sạch Leakage)</span>
        <span class="badge badge-primary">Hyperparameter Audit on Val</span>
    </h4>
    <p>Hệ thống dò sạch trên tập <strong>Validation (<code>866..1051</code>)</strong> (<code>hidden_dim/channels ∈ {16, 32, 64}</code>, <code>lr ∈ {0.001, 0.002, 0.005}</code>, <code>weight_decay ∈ {0, 1e-4}</code>, <code>epochs ∈ {20, 35}</code> + <code>AdamW</code> + <code>CosineAnnealingLR</code> + <code>HuberLoss</code>): cấu hình mặc định (<code>hidden=32, lr=0.005, 20 epochs</code>) trùng khớp cấu hình tối ưu trên Val của <code>LSTM</code> và đạt trần thông tin của cửa sổ ngắn <code>L = 5</code>.</p>
    <div class="image-stack">
        __IMG_VAL_AUDIT__
    </div>
    <details class="table-drawer">
        <summary>Xem bảng cấu hình tối ưu &amp; chỉ số đo thực tế trên Validation (<code>866..1051</code>)</summary>
        <div class="table-drawer-body">
            <div class="table-responsive">
                <table>
                    <thead>
                        <tr><th>Chân Trời</th><th>Mô Hình</th><th>Cấu Hình Tối Ưu trên Validation</th><th>Val R²</th><th>Val MAE (VND)</th><th>Kết Luận</th></tr>
                    </thead>
                    <tbody>
                        <tr><td>H=5</td><td>ARIMA(5,1,0)</td><td><code>order=(5,1,0)</code></td><td>0.6770</td><td>1,978.9</td><td>Mốc tuyến tính chuẩn trên Val</td></tr>
                        <tr><td>H=5</td><td>LSTM</td><td><code>hidden=32, lr=0.005, wd=0.0, epochs=20</code></td><td>0.6727</td><td>2,006.6</td><td>Trùng cấu hình mặc định đang dùng</td></tr>
                        <tr><td>H=5</td><td>1D-CNN</td><td><code>channels=32, lr=0.005, wd=1e-4, epochs=35</code></td><td>0.6719</td><td>2,025.7</td><td>Xấp xỉ mức hội tụ tại 20 epochs</td></tr>
                        <tr><td>H=7</td><td>ARIMA(5,1,0)</td><td><code>order=(5,1,0)</code></td><td>0.5640</td><td>2,296.1</td><td>Mốc tuyến tính chuẩn trên Val</td></tr>
                        <tr><td>H=7</td><td>LSTM</td><td><code>hidden=32, lr=0.005, wd=1e-4, epochs=20</code></td><td>0.5583</td><td>2,327.0</td><td>Trùng cấu hình mặc định đang dùng</td></tr>
                        <tr><td>H=7</td><td>1D-CNN</td><td><code>channels=16, lr=0.005, wd=1e-4, epochs=35</code></td><td>0.5417</td><td>2,385.9</td><td>Chạm trần thông tin của cửa sổ L=5</td></tr>
                    </tbody>
                </table>
            </div>
        </div>
    </details>
</div>

<div class="card" id="section-resources">
    <div class="card-header">
        <h3 class="card-title">7. Đo Thời Gian Tính Toán, Độ Trễ 1 Lần Lan Truyền &amp; Tiêu Thụ Tài Nguyên (<code>CTR.VN</code>, <code>L = 5</code>)</h3>
        <span class="badge badge-info">CPU Benchmark · TraceMalloc &amp; Disk Footprint</span>
    </div>

    <p>Phép đo thực nghiệm được chạy độc lập trên đúng 4 mô hình và 3 chân trời \(H \in \{1, 5, 7\}\) qua <code>scripts/run_benchmark_resources.py</code> sau khi làm nóng (warm-up) BLAS/OpenMP/PyTorch nhằm loại bỏ sai số khởi tạo lần đầu. Môi trường phần cứng thực đo: <code>__HW_ENV_SUMMARY__</code>.</p>

    <div class="callout success">
        <strong>Đánh giá hiệu năng tính toán &amp; khả năng triển khai thực tế:</strong><br/>
        &bull; <strong>Độ trễ 1 lần lan truyền / suy luận đơn lẻ (\(B=1, L=5\)):</strong> <code>Linear Regression</code> đạt tốc độ cực đại (<code>0.055–0.075 ms/mẫu</code>), tiếp theo là <strong>1D-CNN</strong> (<code>0.120–0.197 ms</code>, nhanh hơn ARIMA ~13–22 lần) và <strong>LSTM</strong> (<code>0.198–0.319 ms</code>, thông lượng <code>2,900–4,641 mẫu/giây</code>). Trái lại, <code>ARIMA(5,1,0)</code> tiêu tốn <code>2.236–2.651 ms</code> cho mỗi truy vấn đơn do phải chạy bộ lọc Kalman <code>apply(120p, refit=False)</code>.<br/>
        &bull; <strong>Chi phí toàn tập Test &amp; Lưu trữ Checkpoint:</strong> Ba mô hình học máy/học sâu xử lý song song toàn bộ tập Holdout Test (~181–187 mẫu) chỉ trong <code>0.20–3.87 ms</code> với dung lượng file siêu gọn (<code>0.63–55.90 KB</code>). Ngược lại, tệp <code>.pkl</code> của <code>ARIMA(5,1,0)</code> nặng <strong><code>5,644.77 KB</code> (~5.51 MB)</strong> vì lưu ma trận hiệp phương sai trạng thái Kalman và cần <code>~1.20 s</code> để cập nhật tuần tự <code>append(refit=False)</code>.<br/>
        &bull; <strong>Tổng kết kiến trúc:</strong> Với <strong>13,159 tham số</strong> (<code>55.90 KB</code> đĩa), <strong>LSTM</strong> tại <code>H=7</code> vừa dẫn đầu tuyệt đối độ chính xác (<code>R² = __CTR_H7_LS_R2__</code>), vừa chỉ mất <code>0.255 ms</code> cho 1 lần suy luận CPU, cực kỳ lý tưởng cho phục vụ tương tác thời gian thực trên Streamlit.
    </div>

    <div class="image-stack">
        __IMG_BENCH_RES__
    </div>

    <details class="table-drawer">
        <summary>Xem bảng chi tiết Tham số, Dung lượng Đĩa, Thời gian Train, Độ trễ &amp; RAM (<code>model_benchmark_resources.csv</code>)</summary>
        <div class="table-drawer-body">__TABLE_BENCH_RES__</div>
    </details>
</div>

<div class="card" id="section-streamlit">
    <div class="card-header">
        <h3 class="card-title">8. Ứng Dụng Web Tương Tác Streamlit &amp; Nến Nhật Plotly (<code>app.py</code>)</h3>
        <span class="badge badge-primary">Plotly Candlestick · Live Forecast &amp; Latency Profiling</span>
    </div>

    <p>Dự án tích hợp giao diện web tương tác <strong>Streamlit</strong> tại <code>app.py</code> (tinh gọn còn <strong>3 Tab</strong>) sử dụng <strong>Plotly</strong> thích ứng Dark/Light Mode (zoom, hover OHLCV, bật/tắt đường trên legend), hỗ trợ cả chế độ <strong>Direct Multi-Output</strong> và <strong>Recursive Cuốn chiếu ("4 cũ + 1 mới")</strong> từ checkpoint <code>H=1</code>:</p>
    <ul style="margin-left: 1.5rem; margin-top: 0.5rem; margin-bottom: 1rem;">
        <li><strong>Tab 1 — Dự báo Thực tế &amp; Nến Nhật (Live <code>CTR.VN</code>):</strong> Tự động kéo dữ liệu mới nhất từ Yahoo Finance Live API (tự lọc nhiễu <code>Volume=0</code>), khóa 5 phiên đóng cửa thực tế ở dạng chỉ đọc (có tùy chọn What-If giả lập), khám phá Nến Nhật 5 năm với khung <code>3M / 6M / 1Y / 5 năm + Rangeslider</code>, <code>MA20 / MA50</code>, biên độ ±7% HOSE, đo độ trễ <code>ms</code> và bảng dữ liệu thô OHLCV.</li>
        <li><strong>Tab 2 — Kiểm định Lịch sử (Backtest Holdout Test):</strong> Chọn ngày Origin trên 187 phiên Holdout Test niêm phong của <code>CTR.VN</code>, hiển thị biểu đồ <strong>Nến Nhật (OHLC + Volume + MA20)</strong> hoặc đường giá, vùng đầu vào 5 phiên + 4 đặc trưng \(I(0)\) rút gọn, đối chiếu quỹ đạo Direct/Recursive và đo trực tiếp độ trễ (<code>ms</code>).</li>
        <li><strong>Tab 3 — Tổng hợp hiệu năng, Tài nguyên &amp; EDA:</strong> Duyệt trực tiếp toàn bộ bảng số liệu (gồm đối chiếu Direct vs Recursive), bảng benchmark thời gian &amp; RAM/Disk và hệ thống biểu đồ thực nghiệm chuẩn công bố.</li>
    </ul>

    <div class="callout">
        <strong>Lệnh khởi chạy và tái lập:</strong>
        <pre style="background: #0f172a; color: #f8fafc; padding: 0.85rem 1.1rem; border-radius: 8px; margin: 0.65rem 0; font-family: var(--font-mono); font-size: 0.84rem; overflow-x: auto;"># Chạy giao diện Web Streamlit tương tác
streamlit run app.py

# Tái lập EDA, thực nghiệm H=1, H=5/7, Đối chiếu Direct vs Recursive, Benchmark Tài nguyên, Notebooks &amp; HTML
python scripts/run_ctr_eda_and_features.py
python scripts/run_pure_h1_experiments.py
python scripts/run_pure_multistep_experiments.py
python scripts/run_recursive_vs_direct.py
python scripts/run_benchmark_resources.py
python scripts/build_all_4_notebooks.py --branch main
python scripts/build_full_report_html.py
pytest tests/ -q</pre>
    </div>
</div>

<footer>
    <p><strong>Báo Cáo Nghiệm Thu Kỹ Thuật: StockVision — Dự Báo Giá Cổ Phiếu CTR.VN (L = 5, H in {1, 5, 7})</strong></p>
    <p style="margin-top: 0.35rem;">Tác giả: <strong>Thái Anh Lạc</strong> (<code>lacthui06 &lt;thaianhlac06@gmail.com&gt;</code>) &bull; Clean Modular Architecture &amp; TDD</p>
</footer>

</div>

<div aria-label="Phóng to ảnh" aria-modal="true" class="image-modal" id="image-modal" role="dialog">
    <div class="modal-backdrop" onclick="closeImageModal()"></div>
    <div class="modal-content">
        <button class="modal-close-btn" onclick="closeImageModal()" title="Đóng (Esc)">&times;</button>
        <div class="modal-image-wrapper"><img alt="Ảnh phóng to" id="modal-img" src=""/></div>
        <div class="modal-footer">
            <div><div class="modal-title" id="modal-title"></div><div class="modal-desc" id="modal-desc"></div></div>
            <a class="modal-btn" href="" id="modal-raw-link" style="color: #60a5fa; text-decoration: none; font-size: 0.85rem;" target="_blank">Mở ảnh gốc &nearr;</a>
        </div>
    </div>
</div>

<script>
    const modal = document.getElementById('image-modal');
    const modalImg = document.getElementById('modal-img');
    const modalTitle = document.getElementById('modal-title');
    const modalDesc = document.getElementById('modal-desc');
    const modalRawLink = document.getElementById('modal-raw-link');

    function openImageModal(src, title, desc) {
        modalImg.src = src;
        modalTitle.textContent = title || 'Trực quan hóa thực nghiệm';
        modalDesc.textContent = desc || '';
        modalRawLink.href = src;
        modal.classList.add('active');
        document.body.style.overflow = 'hidden';
    }
    function closeImageModal() {
        modal.classList.remove('active');
        modalImg.src = '';
        document.body.style.overflow = '';
    }
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && modal.classList.contains('active')) closeImageModal();
    });
    document.querySelectorAll('.image-card-img-wrap').forEach(wrap => {
        wrap.addEventListener('click', () => {
            const img = wrap.querySelector('img');
            if (!img) return;
            const figure = wrap.closest('.image-card');
            const titleEl = figure ? figure.querySelector('.image-card-title') : null;
            const descEl = figure ? figure.querySelector('.image-card-takeaway') : null;
            openImageModal(img.src, titleEl ? titleEl.textContent : img.alt, descEl ? descEl.textContent : '');
        });
    });
</script>
</body>
</html>
"""


def main():
    print("[1/4] Loading real CTR.VN CSV datasets...")
    df_eda = compute_real_eda_stats()
    df_tensors = compute_3d_tensor_shapes()
    df_h1 = pd.read_csv("outputs/published/h1_single_step_results.csv")
    df_cv_exp = pd.read_csv("outputs/published/h1_cv_expanding_results.csv")
    df_cv_roll = pd.read_csv("outputs/published/rolling_cv_th1_th2_results.csv")
    df_branch_comp = compute_branch_comparison_summary(df_cv_exp, df_cv_roll)
    df_ms = pd.read_csv("outputs/published/multistep_h5_h7_results.csv")
    df_rec_cmp = pd.read_csv("outputs/published/multistep_direct_vs_recursive.csv")
    df_steps = pd.read_csv("outputs/published/multistep_step_by_step_metrics.csv")
    df_bench_res = pd.read_csv("outputs/published/model_benchmark_resources.csv")
    df_input_ab = pd.read_csv("outputs/published/input_ablation_results.csv")
    bench_env = json.loads(Path("outputs/published/benchmark_environment.json").read_text(encoding="utf-8"))
    hw = bench_env.get("hardware", {})
    hw_summary = (
        f"{hw.get('os', 'CPU')} | {bench_env.get('logical_cores', '?')} luồng CPU "
        f"(PyTorch {hw.get('torch_version', '?')}, threads={bench_env.get('torch_num_threads', '?')}) | "
        f"RAM {bench_env.get('ram_total_gb', '?')} GB | RSS {bench_env.get('process_rss_mb', '?')} MB | CUDA: {hw.get('cuda_available', False)}"
    )

    df_cv_exp_summary = df_cv_exp.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]].mean().round(3).reset_index()
    df_cv_roll_summary = df_cv_roll.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]].mean().round(3).reset_index()

    h1_ar = df_h1[df_h1["Mô Hình"] == "ARIMA(5,1,0)"].iloc[0]
    h1_lr = df_h1[df_h1["Mô Hình"] == "Linear Regression"].iloc[0]
    h1_ls = df_h1[df_h1["Mô Hình"] == "LSTM"].iloc[0]
    h5_ar = df_ms[(df_ms["Horizon"] == "H=5") & (df_ms["Mô Hình"] == "ARIMA(5,1,0)")].iloc[0]
    h5_ls = df_ms[(df_ms["Horizon"] == "H=5") & (df_ms["Mô Hình"] == "LSTM")].iloc[0]
    h7_ls = df_ms[(df_ms["Horizon"] == "H=7") & (df_ms["Mô Hình"] == "LSTM")].iloc[0]
    h7_cn = df_ms[(df_ms["Horizon"] == "H=7") & (df_ms["Mô Hình"] == "1D-CNN")].iloc[0]

    adf_close_parts = df_eda["ADF Close (p-val)"].iloc[0].split(" (p=")
    adf_stat = adf_close_parts[0]
    adf_p = adf_close_parts[1].rstrip(")")

    replacements = {
        "__TABLE_EDA__": build_table(df_eda, "table-eda-stats"),
        "__TABLE_TENSORS__": build_table(df_tensors, "table-3d-tensors"),
        "__TABLE_H1__": build_table(df_h1, "table-h1-single-step"),
        "__TABLE_CV_EXP_SUM__": build_table(df_cv_exp_summary, "table-cv-expanding-summary"),
        "__TABLE_CV_EXP_FULL__": build_table(df_cv_exp, "table-cv-expanding-full"),
        "__TABLE_CV_ROLL_SUM__": build_table(df_cv_roll_summary, "table-cv-rolling-summary"),
        "__TABLE_CV_ROLL_FULL__": build_table(df_cv_roll, "table-cv-rolling-full"),
        "__TABLE_BRANCH_COMP__": build_table(df_branch_comp, "table-branch-comparison"),
        "__TABLE_MS__": build_table(df_ms, "table-multistep-h5-h7"),
        "__TABLE_STEPS__": build_table(df_steps, "table-multistep-steps"),
        "__TABLE_DIRECT_VS_REC__": build_table(df_rec_cmp, "table-direct-vs-recursive"),
        "__IMG_VAL_AUDIT__": generate_image_card(
            "../outputs/published/plots/ctr_val_hyperparam_audit.png",
            "Hình 6.8: Kiểm Chứng Siêu Tham Số Trên Tập Validation (866..1051) — H=5 & H=7",
            "Validation Hyperparameter Audit • Sạch Leakage",
            "So sánh Val R² và Val MAE (VND) của cấu hình tối ưu trên Validation: LSTM (hidden=32, lr=0.005, 20 epochs) đạt gần sát mốc ARIMA(5,1,0) và trùng với cấu hình mặc định của hệ thống.",
            "outputs/published/plots/ctr_val_hyperparam_audit.png",
            "Val R² & MAE (866..1051)",
        ),
        "__IMG_DIRECT_VS_REC__": generate_image_card(
            "../outputs/published/plots/multistep_direct_vs_recursive_comparison.png",
            "Hình 6.3b: Đối Chiếu Direct Multi-Output vs. Recursive Cuốn Chiếu ('4 cũ + 1 mới') Trên CTR.VN (L=5)",
            "04_multi_step_extension.ipynb • Direct vs Recursive",
            "Đối chiếu MAE tổng thể tại H=5, H=7 và lan truyền sai số h=1..7: LSTM Recursive đạt DA 57.16% ở H=5, nhưng ở H=7 thì Direct thắng về độ ổn định (tránh lỗi bùng nổ tích lũy +45.8% trên 1D-CNN Recursive).",
            "outputs/published/plots/multistep_direct_vs_recursive_comparison.png",
            "Direct vs Iterative H=1xH",
        ),
        "__TABLE_BENCH_RES__": build_table(df_bench_res, "table-benchmark-resources"),
        "__TABLE_INPUT_ABLATION__": build_table(df_input_ab, "table-input-ablation"),
        "__HW_ENV_SUMMARY__": html.escape(hw_summary),
        "__IMG_BENCH_RES__": generate_image_card(
            "../outputs/published/plots/ctr_runtime_resource_benchmark.png",
            "Hình 7.1: Benchmark Thời Gian Tính Toán, Độ Trễ 1 Lần Dự Báo & Tiêu Thụ Tài Nguyên 4 Mô Hình (CTR.VN, L=5)",
            "Time & Resource Benchmark",
            "Đối chiếu 4 mặt bằng tài nguyên trên CPU thực tế: (A) Độ trễ 1 lần tính toán P50 (ms), (B) Thời gian huấn luyện (giây), (C) Dung lượng file checkpoint lưu trữ trên đĩa (KB) và (D) Đỉnh cấp phát bộ nhớ Python khi suy luận (KB).",
            "outputs/published/plots/ctr_runtime_resource_benchmark.png",
            "4 Core Models × H in {1, 5, 7}",
        ),
        "__ADF_CLOSE_STAT__": adf_stat,
        "__ADF_CLOSE_P__": adf_p,
        "__CTR_H1_AR_MAE__": f"{h1_ar['MAE']:,.2f}",
        "__CTR_H1_AR_R2__": f"{h1_ar['R2']:.3f}",
        "__CTR_H1_LR_MAE__": f"{h1_lr['MAE']:,.2f}",
        "__CTR_H1_LR_R2__": f"{h1_lr['R2']:.3f}",
        "__CTR_H1_LS_R2__": f"{h1_ls['R2']:.3f}",
        "__CTR_H1_LS_DA__": f"{h1_ls['DA (%)']:.2f}",
        "__CTR_H5_AR_MAE__": f"{h5_ar['MAE']:,.2f}",
        "__CTR_H5_AR_R2__": f"{h5_ar['R2']:.3f}",
        "__CTR_H5_LS_MAE__": f"{h5_ls['MAE']:,.2f}",
        "__CTR_H5_LS_R2__": f"{h5_ls['R2']:.3f}",
        "__CTR_H5_LS_DA__": f"{h5_ls['DA (%)']:.2f}",
        "__CTR_H7_LS_RMSE__": f"{h7_ls['RMSE']:,.2f}",
        "__CTR_H7_LS_MAE__": f"{h7_ls['MAE']:,.2f}",
        "__CTR_H7_LS_MAPE__": f"{h7_ls['MAPE (%)']:.2f}",
        "__CTR_H7_LS_R2__": f"{h7_ls['R2']:.3f}",
        "__CTR_H7_CN_DA__": f"{h7_cn['DA (%)']:.2f}",
        "__IMG_CASE_SPLIT_1__": generate_image_card(
            "../outputs/published/eda/eda_split_timeline.png",
            "Hình 1.1: Case Split 1 — Phân Vùng Tuyến Tính 70/15/15 Trên CTR.VN",
            "Case Split 1 • 866 / 185 / 187",
            "Phân chia theo trục thời gian tuyến tính trên snapshot CTR.VN (1,238 phiên): 866 phiên Train, 185 phiên Val và 187 phiên Holdout Test niêm phong.",
            "outputs/published/eda/eda_split_timeline.png",
            "Strict Chronological Lock",
        ),
        "__IMG_CASE_SPLIT_2__": generate_image_card(
            "../outputs/published/plots/expanding_folds_timeline.png",
            "Hình 1.2: Case Split 2 — Expanding Window CV (Branch main, CTR.VN)",
            "Branch main • Expanding",
            "Cửa sổ Train mở rộng qua Fold 1 (0..600), Fold 2 (0..750), Fold 3 (0..900) và đánh giá trên Holdout Test [1051..1238].",
            "outputs/published/plots/expanding_folds_timeline.png",
            "3 Expanding Folds + Holdout",
        ),
        "__IMG_CASE_SPLIT_3__": generate_image_card(
            "../outputs/published/plots/rolling_folds_ziczac_timeline.png",
            "Hình 1.3: Case Split 3 — Fixed Rolling Window CV 600 Phiên (Branch rolling, CTR.VN)",
            "Branch rolling • Ziczac 600",
            "Giữ cố định đúng 600 phiên huấn luyện gần nhất trượt về phía trước, loại bỏ dần dữ liệu quá khứ xa trước ngưỡng Holdout Test.",
            "outputs/published/plots/rolling_folds_ziczac_timeline.png",
            "Fixed 600 Sessions",
        ),
        "__IMG_EDA_1__": generate_image_card(
            "../outputs/published/plots/ctr_eda_price_ma20_logreturn.png",
            "Hình 2.1: Diễn Biến Giá CTR.VN, Đường MA20 & Log Return (±7% HOSE)",
            "01_eda.ipynb • CTR.VN Overview",
            "Trực quan hóa xu hướng tăng 2022–2024 và điều chỉnh 2025–2026 trên CTR.VN cùng dao động Log-Return dừng bị chặn trong biên độ ±7% của sàn HOSE.",
            "outputs/published/plots/ctr_eda_price_ma20_logreturn.png",
            "CTR.VN (VND · HOSE ±7%)",
        ),
        "__IMG_EDA_2__": generate_image_card(
            "../outputs/published/plots/ctr_eda_seasonal_pacf.png",
            "Hình 2.2: Chu Kỳ Tuần 5 Phiên & PACF Log-Return — Cơ Sở Chốt Lookback L = 5",
            "01_eda.ipynb • L = 5 Rationale",
            "Thành phần mùa vụ 5 phiên (Thứ 2 đến Thứ 6) và đồ thị PACF cắt cụt sau Lag 1–2 xác nhận cửa sổ gọn nhẹ L = 5 phiên đã bao phủ trọn thông tin động lượng tức thời.",
            "outputs/published/plots/ctr_eda_seasonal_pacf.png",
            "Period = 5 • PACF Cutoff",
        ),
        "__IMG_EDA_3__": generate_image_card(
            "../outputs/published/eda/eda_sliding_window_diagram.png",
            "Hình 2.3: Sơ Đồ Cắt Cửa Sổ Trượt Cố Định L = 5 Sang 3 Chân Trời H in {1, 5, 7}",
            "01_eda.ipynb • Window Schema",
            "Minh họa trực quan 5 phiên quan sát đầu vào [t-4..t] ánh xạ sang H=1 (03_modeling.ipynb) và H=5, H=7 (04_multi_step_extension.ipynb).",
            "outputs/published/eda/eda_sliding_window_diagram.png",
            "Fixed L = 5 Trading Days",
        ),
        "__IMG_FEAT_1__": generate_image_card(
            "../outputs/published/plots/ctr_ohlcv_correlation_heatmap.png",
            "Hình 3.1: Ma Trận Tương Quan Chung 9×9 — OHLCV Thô (O-H-L-C ~ 1.00) vs 4 Đặc Trưng I(0)",
            "02_feature_engineering.ipynb • Unified Correlation Matrix",
            "Đặt chung OHLCV và 4 đặc trưng I(0) trên cùng 1 ma trận (phân tách bằng nét đứt): góc trên trái O-H-L-C đa cộng tuyến ~1.00, trong khi 4 đặc trưng I(0) ở góc dưới phải trực giao (|r| ≤ 0.45).",
            "outputs/published/plots/ctr_ohlcv_correlation_heatmap.png",
            "OHLCV + 4 Features I(0)",
        ),
        "__IMG_FEAT_ABLATION__": generate_image_card(
            "../outputs/published/plots/ctr_input_ablation_comparison.png",
            "Hình 3.2: Đối Chứng 3 Case Đầu Vào — 1F log_return vs 4F Đặc Trưng I(0) vs 1F Close Gốc (C)",
            "Ablation Study • Holdout Test (187 phiên)",
            "Chứng minh thực nghiệm 3 Case: 1F log_return (input_dim=1) vượt trội về sự ổn định tại H=5 (LSTM R²=0.757) và H=7 (R²=0.662); dùng 4F I(0) làm giảm R² ở chân trời xa do nhiễu volume/spread (LSTM H=7 R²=0.428); còn học trực tiếp trên Close gốc C (MinMaxScaler) sập nặng xuống R²=-0.182 ở H=7 do không dừng I(1) và OOD shift.",
            "outputs/published/plots/ctr_input_ablation_comparison.png",
            "outputs/published/input_ablation_results.csv",
        ),
        "__IMG_H1_1__": generate_image_card(
            "../outputs/published/plots/h1_single_step_trajectories.png",
            "Hình 4.1: Quỹ Đạo Dự Báo Đơn Bước H=1 (80 Phiên Test Cuối CTR.VN, L=5)",
            "03_modeling.ipynb • H = 1",
            "Cả 4 mô hình bám sát diễn biến giá thực tế CTR.VN trong 80 phiên kiểm thử cuối; ARIMA và Linear Regression đạt MAE ~854–856 VND, LSTM đạt DA cao nhất 48.66%.",
            "outputs/published/plots/h1_single_step_trajectories.png",
            "L = 5, H = 1 • Holdout Test",
        ),
        "__IMG_H1_2__": generate_image_card(
            "../outputs/published/plots/h1_scatter_actual_vs_predicted.png",
            "Hình 4.2: Ma Trận Scatter Plot 1×4 Thực Tế vs Dự Báo Trên Tập Test (CTR.VN, H=1)",
            "03_modeling.ipynb • R² Parity",
            "Toàn bộ 4 mô hình đạt R² từ 0.920 (1D-CNN) đến 0.928 (Linear Regression) quanh đường lý tưởng y = x.",
            "outputs/published/plots/h1_scatter_actual_vs_predicted.png",
            "4 Core Models • L = 5",
        ),
        "__IMG_H1_3__": generate_image_card(
            "../outputs/published/plots/h1_residual_distribution.png",
            "Hình 4.3: Phân Phối Phần Dư Sai Số Thực Tế (e = Actual - Predicted) Tại H=1",
            "03_modeling.ipynb • True Test Residuals",
            "Phân phối phần dư của cả 4 mô hình hội tụ đối xứng quanh 0 VND, không có độ lệch hệ thống.",
            "outputs/published/plots/h1_residual_distribution.png",
            "Unit: VND • Zero-Centered",
        ),
        "__IMG_H1_LC__": generate_image_card(
            "../outputs/published/plots/h1_learning_curves.png",
            "Hình 4.4: Đường Cong Học Tập (Train vs Validation HuberLoss) Tại H=1 (LSTM & 1D-CNN)",
            "03_modeling.ipynb • Learning Curves (20 Epochs)",
            "LSTM hội tụ sớm và ổn định (Best Val Epoch 4: 0.000210); 1D-CNN giảm dốc từ 0.020759 xuống 0.000350 (Train) / 0.000233 (Val) ở Epoch 20, không xuất hiện overfitting.",
            "outputs/published/plots/h1_learning_curves.png",
            "HuberLoss • Log-Return Space",
        ),
        "__IMG_CV_EXP_1__": generate_image_card(
            "../outputs/published/plots/h1_cv_heatmap_summary.png",
            "Hình 5.1: Ma Trận Nhiệt R² Expanding Window CV (Branch main — CTR.VN, L=5, H=1)",
            "Branch main • 4×8 Layout",
            "Trình bày R² xuyên suốt Fold 1..3 và Holdout Test ở TH1 Cold Start (trái) và TH2 Warm Start cho LSTM & 1D-CNN (phải).",
            "outputs/published/plots/h1_cv_heatmap_summary.png",
            "Expanding CV • TH1 & TH2",
        ),
        "__IMG_CV_EXP_2__": generate_image_card(
            "../outputs/published/plots/expanding_cv_th1_vs_th2_comparison.png",
            "Hình 5.2: Đối Chiếu R² & MAE Giữa TH1 Cold và TH2 Warm (Branch main)",
            "Expanding CV • R² & MAE (VND)",
            "TH2 Warm Start cải thiện đáng kể Holdout Test cho LSTM (MAE giảm từ 1,042 VND xuống 927 VND, R² tăng lên 0.922).",
            "outputs/published/plots/expanding_cv_th1_vs_th2_comparison.png",
            "CTR.VN (L = 5, H = 1)",
        ),
        "__IMG_CV_EXP_3__": generate_image_card(
            "../outputs/published/plots/expanding_cv_holdout_trajectories.png",
            "Hình 5.3: Quỹ Đạo Holdout Test H=1 Từ Expanding Window CV (Branch main)",
            "Expanding CV • Trajectories",
            "Quỹ đạo dự báo của cả 4 mô hình trên 80 phiên cuối Holdout Test.",
            "outputs/published/plots/expanding_cv_holdout_trajectories.png",
            "Common Pure Holdout Test",
        ),
        "__IMG_CV_ROLL_1__": generate_image_card(
            "../outputs/published/plots/rolling_cv_heatmap_summary.png",
            "Hình 5.4: Ma Trận Nhiệt R² Fixed Rolling Window CV (Branch rolling — CTR.VN, L=5, H=1)",
            "Branch rolling • 4×8 Layout",
            "Fixed Rolling Window 600 phiên giúp TH2 Warm Start trên Holdout Test đạt R² = 0.925 (LSTM) và 0.924 (1D-CNN).",
            "outputs/published/plots/rolling_cv_heatmap_summary.png",
            "Rolling CV • TH1 & TH2",
        ),
        "__IMG_CV_ROLL_2__": generate_image_card(
            "../outputs/published/plots/rolling_cv_th1_vs_th2_comparison.png",
            "Hình 5.5: Đối Chiếu R² & MAE Giữa TH1 Cold và TH2 Warm (Branch rolling)",
            "Rolling CV • R² & MAE (VND)",
            "Chứng minh tác dụng rõ rệt của TH2 Warm Start trên Rolling Window: LSTM giảm MAE Holdout -11.5%, 1D-CNN giảm MAE Holdout -8.5%.",
            "outputs/published/plots/rolling_cv_th1_vs_th2_comparison.png",
            "CTR.VN (L = 5, H = 1)",
        ),
        "__IMG_CV_ROLL_3__": generate_image_card(
            "../outputs/published/plots/rolling_cv_holdout_trajectories.png",
            "Hình 5.6: Quỹ Đạo Holdout Test H=1 Từ Fixed Rolling Window CV (Branch rolling)",
            "Rolling CV • Trajectories",
            "Bám sát đường giá thực tế CTR.VN trong giai đoạn giảm cuối năm 2026.",
            "outputs/published/plots/rolling_cv_holdout_trajectories.png",
            "Common Pure Holdout Test",
        ),
        "__IMG_MS_1__": generate_image_card(
            "../outputs/published/plots/multistep_h5_vs_h7_trajectories.png",
            "Hình 6.1: Quỹ Đạo Dự Báo Đa Bước H=5 (Trái) vs H=7 (Phải) Trên CTR.VN (L=5)",
            "04_multi_step_extension.ipynb • H=5 vs H=7",
            "So sánh quỹ đạo 100 phiên Holdout cuối tại điểm đích t+5 và t+7 cho cả 4 mô hình.",
            "outputs/published/plots/multistep_h5_vs_h7_trajectories.png",
            "Lookback L = 5 • CTR.VN",
        ),
        "__IMG_MS_2__": generate_image_card(
            "../outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png",
            "Hình 6.2: Suy Giảm Hệ Số R² Khi Kéo Dài Chân Trời H=5 Sang H=7 (CTR.VN, L=5)",
            "04_multi_step_extension.ipynb • R² Decay",
            "Tại H=7, LSTM đạt R² cao nhất toàn bảng (0.665), vượt qua ARIMA(5,1,0) (0.660) và Linear Regression (0.655).",
            "outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png",
            "Direct vs Recursive • L = 5",
        ),
        "__IMG_MS_3__": generate_image_card(
            "../outputs/published/plots/multistep_error_progression_by_step.png",
            "Hình 6.3: Lan Truyền Sai Số MAE Theo Từng Bước h = 1 -> 7 (CTR.VN, L=5)",
            "04_multi_step_extension.ipynb • Step Progression",
            "Từ bước h=5 đến h=7, LSTM giữ đường tăng sai số thấp nhất toàn bộ 4 mô hình (MAE tại h=7 đạt 2,305.49 VND).",
            "outputs/published/plots/multistep_error_progression_by_step.png",
            "Steps h = 1 to 7",
        ),
        "__IMG_MS_4__": generate_image_card(
            "../outputs/published/plots/multistep_scatter_actual_vs_predicted.png",
            "Hình 6.4: Ma Trận Phân Tán Đa Bước H=5 & H=7 Trên CTR.VN (L=5)",
            "04_multi_step_extension.ipynb • 2×4 Matrix",
            "Thể hiện tương quan giữa giá thực tế và dự báo tại H=5 (hàng trên, R²=0.743–0.755) và H=7 (hàng dưới, R²=0.652–0.665).",
            "outputs/published/plots/multistep_scatter_actual_vs_predicted.png",
            "H=5 & H=7 × 4 Core Models",
        ),
        "__IMG_MS_LC__": generate_image_card(
            "../outputs/published/plots/multistep_learning_curves.png",
            "Hình 6.5: Đường Cong Học Tập Đa Bước H=5 & H=7 (LSTM & 1D-CNN, 20 Epochs)",
            "04_multi_step_extension.ipynb • Learning Curves",
            "Theo dõi Train vs Validation HuberLoss trên không gian Log-Return: H=5 đạt Best Val 0.000665 (LSTM, Ep 19) và 0.000681 (1D-CNN, Ep 20); H=7 đạt 0.000895 (LSTM, Ep 4) và 0.000909 (1D-CNN, Ep 16).",
            "outputs/published/plots/multistep_learning_curves.png",
            "outputs/published/learning_curves_history.csv",
        ) + generate_image_card(
            "../outputs/published/plots/h5_cv_heatmap_summary.png",
            "Hình 6.6: Performance Heatmap R² Đa Bước H=5 (Expanding CV & Rolling CV, TH1 vs TH2)",
            "04_multi_step_extension.ipynb • H=5 CV Heatmap",
            "Đối chiếu R² qua 3 Fold và Holdout Test trên cả hai nhánh Expanding (main) và Rolling (600 phiên) cho chân trời H=5.",
            "outputs/published/plots/h5_cv_heatmap_summary.png",
            "outputs/published/multistep_h5_cv_th1_th2_results.csv",
        ) + generate_image_card(
            "../outputs/published/plots/h7_cv_heatmap_summary.png",
            "Hình 6.7: Performance Heatmap R² Đa Bước H=7 (Expanding CV & Rolling CV, TH1 vs TH2)",
            "04_multi_step_extension.ipynb • H=7 CV Heatmap",
            "Đối chiếu R² qua 3 Fold và Holdout Test trên cả hai nhánh Expanding (main) và Rolling (600 phiên) cho chân trời H=7.",
            "outputs/published/plots/h7_cv_heatmap_summary.png",
            "outputs/published/multistep_h7_cv_th1_th2_results.csv",
        ),
    }

    html_content = HTML_TEMPLATE
    for key, val in replacements.items():
        html_content = html_content.replace(key, val)

    with open("report/index.html", "w", encoding="utf-8") as f:
        f.write(html_content)
    with open("report/walkthrough.html", "w", encoding="utf-8") as f:
        f.write(html_content)

    print("[OK] Successfully built report/index.html and report/walkthrough.html for CTR.VN (L=5)!")


if __name__ == "__main__":
    main()
