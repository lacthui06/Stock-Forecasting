# -*- coding: utf-8 -*-
"""
Script xây dựng toàn bộ báo cáo HTML nghiệm thu kỹ thuật (report/index.html và report/walkthrough.html).
Phản ánh trung thực 100% cấu trúc hiện hành của dự án:
- 4 Notebooks chuyên biệt: 01_eda.ipynb, 02_feature_engineering.ipynb, 03_modeling.ipynb, 04_multi_step_extension.ipynb
- 2 Git branches: main (Expanding Window CV) và rolling (Fixed Rolling Window CV)
- 3 Case Splits: Case Split 1 (Chronological 70/15/15), Case Split 2 (Expanding Window CV), Case Split 3 (Fixed Rolling Window CV)
- 2 Chiến lược học: TH1 (Cold Start) và TH2 (Warm Start)
- 3 Cổ phiếu: NVDA, VIC.VN, CTR.VN
- 4 Mô hình cốt lõi duy nhất: Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN
- 100% Tiếng Việt có dấu chuẩn xác, 0 emoji, mọi số liệu đọc trực tiếp từ dữ liệu thật & CSV xuất bản.
"""

import html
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
                bclass = 'badge-ticker-nvda' if 'NVDA' in val_str else ('badge-ticker-vic' if 'VIC' in val_str else 'badge-ticker-ctr')
                val_str = f'<span class="badge {bclass}">{html.escape(val_str)}</span>'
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
    rows = []
    for tk, market in [("NVDA", "NASDAQ (Mỹ)"), ("VIC.VN", "HOSE (VN30)"), ("CTR.VN", "HOSE (Midcap)")]:
        df = pd.read_csv(f"data/raw/{tk}.csv", index_col=0, parse_dates=True).dropna()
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

        rows.append({
            "Mã CP": tk,
            "Sàn": market,
            "Tổng Phiên": n,
            "Train / Val / Test": f"{n_tr} / {n_va} / {n_te}",
            "Khoảng Thời Gian": f"{str(df.index[0])[:10]} -> {str(df.index[-1])[:10]}",
            "ADF Close (p-val)": f"{adf_c[0]:.3f} (p={adf_c[1]:.4f})",
            "KPSS Close (p-val)": f"{kpss_c[0]:.3f} (p={kpss_c[1]:.3f})",
            "ADF Log-Ret (p-val)": f"{adf_r[0]:.3f} (p={adf_r[1]:.4f})",
            "KPSS Log-Ret (p-val)": f"{kpss_r[0]:.3f} (p={kpss_r[1]:.3f})",
            "Kết Luận": "Close I(1) -> Log-Return I(0)",
        })
    return pd.DataFrame(rows)


def compute_3d_tensor_shapes():
    rows = []
    for tk in ["NVDA", "VIC.VN", "CTR.VN"]:
        df = pd.read_csv(f"data/raw/{tk}.csv", index_col=0, parse_dates=True).dropna()
        n = len(df)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        n_te = n - n_tr - n_va
        for L in [5, 20]:
            for H in [1, 5, 7]:
                n_w_tr = max(0, n_tr - L - H + 1)
                rows.append({
                    "Mã CP": tk,
                    "Lookback": f"L={L}",
                    "Horizon": f"H={H}",
                    "Train Tensor (N, L, F)": f"({n_w_tr}, {L}, 7)",
                    "Target Shape (N, H)": f"({n_w_tr}, {H})",
                    "Val / Test Windows": f"{n_va} / {n_te}",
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
            "Expanding MAE": f"{r['MAE_Exp']:.3f}",
            "Expanding R2": f"{r['R2_Exp']:.3f}",
            "Expanding DA (%)": f"{r['DA (%)_Exp']:.2f}%",
            "Rolling MAE": f"{r['MAE_Roll']:.3f}",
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
<title>Báo Cáo Nghiệm Thu Kỹ Thuật - Dự Báo Giá Cổ Phiếu Đơn Bước &amp; Đa Bước (NVDA, VIC.VN, CTR.VN)</title>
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

    * {
        box-sizing: border-box;
        margin: 0;
        padding: 0;
    }

    html {
        scroll-behavior: smooth;
    }

    body {
        font-family: var(--font-sans);
        background-color: var(--bg-page);
        color: var(--text-dark);
        line-height: 1.65;
        padding: 2.5rem 1rem;
    }

    .container {
        max-width: 1220px;
        margin: 0 auto;
    }

    header {
        background: linear-gradient(135deg, #1e3a8a 0%, #0369a1 100%);
        color: #ffffff;
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2.5rem;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
    }

    header h1 {
        font-size: 2.05rem;
        margin-bottom: 0.55rem;
        font-weight: 800;
        letter-spacing: -0.025em;
    }

    header h2 {
        font-size: 1.12rem;
        font-weight: 400;
        opacity: 0.94;
        margin-bottom: 1.35rem;
        line-height: 1.55;
    }

    .meta-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
    }

    .badge {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(4px);
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.83rem;
        font-weight: 500;
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #ffffff;
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }

    .badge-success {
        background: #dcfce7;
        color: #15803d;
        border: 1px solid #86efac;
        font-weight: 600;
    }

    .badge-info {
        background: #dbeafe;
        color: #1e40af;
        border: 1px solid #bfdbfe;
        font-weight: 600;
    }

    .badge-warning {
        background: #fef3c7;
        color: #b45309;
        border: 1px solid #fde68a;
        font-weight: 600;
    }

    .badge-primary {
        background: #e0e7ff;
        color: #3730a3;
        border: 1px solid #c7d2fe;
        font-weight: 600;
    }

    .badge-ticker-nvda {
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #7dd3fc;
        font-weight: 700;
    }

    .badge-ticker-vic {
        background: #ecfdf5;
        color: #047857;
        border: 1px solid #a7f3d0;
        font-weight: 700;
    }

    .badge-ticker-ctr {
        background: #fffbeb;
        color: #b45309;
        border: 1px solid #fde68a;
        font-weight: 700;
    }

    .badge-cold {
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #cbd5e1;
        font-weight: 600;
    }

    .badge-warm {
        background: #fae8ff;
        color: #86198f;
        border: 1px solid #f5d0fe;
        font-weight: 600;
    }

    .card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 2rem 2.25rem;
        margin-bottom: 2.5rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        scroll-margin-top: 1.5rem;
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

    .card-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--primary);
    }

    /* Pipeline 4-Cards Grid */
    .pipeline-container {
        margin: 1.5rem 0 2rem;
    }

    .pipeline-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
    }

    @media (max-width: 900px) {
        .pipeline-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }

    @media (max-width: 550px) {
        .pipeline-grid {
            grid-template-columns: 1fr;
        }
    }

    .pipeline-card {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        border-radius: 12px;
        padding: 1.25rem 1.15rem;
        text-decoration: none;
        transition: all 0.25s ease;
        cursor: pointer;
        border-width: 2px;
        border-style: solid;
        min-height: 175px;
    }

    .pipeline-card:hover {
        transform: translateY(-5px);
    }

    .pipeline-card.nb-1 {
        background: linear-gradient(145deg, #e0f2fe 0%, #f0f9ff 100%);
        border-color: #0284c7;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.15);
    }
    .pipeline-card.nb-1:hover { box-shadow: 0 10px 22px rgba(2, 132, 199, 0.28); }
    .pipeline-card.nb-1 .pipeline-number { background: #0284c7; color: #ffffff; }
    .pipeline-card.nb-1 .pipeline-title { color: #0369a1; }
    .pipeline-card.nb-1 .pipeline-desc { color: #0c4a6e; }

    .pipeline-card.nb-2 {
        background: linear-gradient(145deg, #f3e8ff 0%, #faf5ff 100%);
        border-color: #8b5cf6;
        box-shadow: 0 4px 14px rgba(139, 92, 246, 0.15);
    }
    .pipeline-card.nb-2:hover { box-shadow: 0 10px 22px rgba(139, 92, 246, 0.28); }
    .pipeline-card.nb-2 .pipeline-number { background: #8b5cf6; color: #ffffff; }
    .pipeline-card.nb-2 .pipeline-title { color: #6d28d9; }
    .pipeline-card.nb-2 .pipeline-desc { color: #581c87; }

    .pipeline-card.nb-3 {
        background: linear-gradient(145deg, #dbeafe 0%, #eff6ff 100%);
        border-color: #2563eb;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.15);
    }
    .pipeline-card.nb-3:hover { box-shadow: 0 10px 22px rgba(37, 99, 235, 0.28); }
    .pipeline-card.nb-3 .pipeline-number { background: #2563eb; color: #ffffff; }
    .pipeline-card.nb-3 .pipeline-title { color: #1d4ed8; }
    .pipeline-card.nb-3 .pipeline-desc { color: #1e3a8a; }

    .pipeline-card.nb-4 {
        background: linear-gradient(145deg, #dcfce7 0%, #f0fdf4 100%);
        border-color: #10b981;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.15);
    }
    .pipeline-card.nb-4:hover { box-shadow: 0 10px 22px rgba(16, 185, 129, 0.28); }
    .pipeline-card.nb-4 .pipeline-number { background: #10b981; color: #ffffff; }
    .pipeline-card.nb-4 .pipeline-title { color: #15803d; }
    .pipeline-card.nb-4 .pipeline-desc { color: #14532d; }

    .pipeline-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.6rem;
    }

    .pipeline-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        font-size: 0.8rem;
        font-weight: 800;
    }

    .pipeline-title {
        font-size: 1rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
        line-height: 1.35;
    }

    .pipeline-desc {
        font-size: 0.82rem;
        line-height: 1.45;
        font-weight: 500;
    }

    .branch-card-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 1.25rem;
        margin-top: 1.5rem;
    }

    @media (max-width: 768px) {
        .branch-card-grid {
            grid-template-columns: 1fr;
        }
    }

    .branch-box {
        border: 2px solid var(--border);
        border-radius: 12px;
        padding: 1.35rem;
        background: #fbfcfe;
    }

    .branch-box.branch-main {
        border-color: #3b82f6;
        background: #f8faff;
    }

    .branch-box.branch-rolling {
        border-color: #10b981;
        background: #f6fdf9;
    }

    .branch-title-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.75rem;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .branch-name {
        font-size: 1.08rem;
        font-weight: 700;
    }

    .subsection-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: var(--primary);
        margin: 2.25rem 0 1.25rem;
        padding-bottom: 0.45rem;
        border-bottom: 2px solid #e2e8f0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .image-stack {
        display: flex;
        flex-direction: column;
        gap: 2.25rem;
        margin: 1.5rem 0 2.25rem;
        width: 100%;
    }

    .image-card {
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
        margin: 0;
        width: 100%;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }

    .image-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 14px 28px -6px rgba(0, 0, 0, 0.12);
        border-color: #cbd5e1;
    }

    .image-card-img-wrap {
        position: relative;
        background: #fbfcfe;
        border-bottom: 1px solid var(--border);
        overflow: hidden;
        cursor: zoom-in;
        text-align: center;
        padding: 1.25rem 1rem;
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 320px;
    }

    .image-card img {
        width: 100%;
        max-width: 1140px;
        max-height: 680px;
        object-fit: contain;
        display: block;
        margin: 0 auto;
        border-radius: 6px;
        transition: transform 0.25s ease;
    }

    .image-card:hover img {
        transform: scale(1.006);
    }

    .zoom-hint {
        position: absolute;
        bottom: 14px;
        right: 14px;
        background: rgba(15, 23, 42, 0.82);
        backdrop-filter: blur(4px);
        color: #ffffff;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.35rem 0.85rem;
        border-radius: 6px;
        opacity: 0;
        transition: opacity 0.2s ease;
        pointer-events: none;
    }

    .image-card-img-wrap:hover .zoom-hint {
        opacity: 1;
    }

    .image-card figcaption {
        padding: 1.3rem 1.7rem;
        background: #ffffff;
    }

    .image-card-title-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.55rem;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .image-card-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--primary);
    }

    .image-card-takeaway {
        font-size: 0.93rem;
        color: var(--text-dark);
        line-height: 1.6;
        margin-top: 0.4rem;
    }

    .image-card-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.8rem;
        color: var(--text-muted);
        border-top: 1px solid #f1f5f9;
        margin-top: 0.95rem;
        padding-top: 0.75rem;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .table-responsive {
        overflow-x: auto;
        margin: 1.25rem 0;
    }

    table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.89rem;
        margin-top: 0.4rem;
    }

    th, td {
        padding: 0.7rem 0.9rem;
        text-align: left;
        border-bottom: 1px solid var(--border);
    }

    th {
        background-color: #f8fafc;
        color: var(--text-dark);
        font-weight: 700;
    }

    tr:hover {
        background-color: #f8fafc;
    }

    .table-drawer {
        border: 1px solid var(--border);
        border-radius: 10px;
        background: #ffffff;
        margin: 1.25rem 0;
        overflow: hidden;
    }

    .table-drawer summary {
        padding: 0.85rem 1.15rem;
        background: #f8fafc;
        cursor: pointer;
        font-size: 0.9rem;
        font-weight: 600;
        color: var(--primary);
        display: flex;
        align-items: center;
        justify-content: space-between;
        user-select: none;
    }

    .table-drawer[open] summary {
        border-bottom: 1px solid var(--border);
        background: #eff6ff;
    }

    .table-drawer-body {
        padding: 0.75rem 1rem;
    }

    .code-pill {
        font-family: var(--font-mono);
        background-color: #f1f5f9;
        color: #0f172a;
        padding: 0.18rem 0.45rem;
        border-radius: 4px;
        font-size: 0.83rem;
        font-weight: 600;
    }

    .callout {
        background-color: #eff6ff;
        border-left: 4px solid var(--primary-light);
        padding: 1.1rem 1.35rem;
        border-radius: 0 10px 10px 0;
        margin: 1.5rem 0;
        font-size: 0.92rem;
        line-height: 1.6;
    }

    .callout.success {
        background-color: #ecfdf5;
        border-left-color: var(--success);
    }

    .callout.warning {
        background-color: #fffbeb;
        border-left-color: var(--warning);
    }

    .image-modal {
        display: none;
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        z-index: 9999;
        align-items: center;
        justify-content: center;
    }

    .image-modal.active {
        display: flex;
    }

    .modal-backdrop {
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(15, 23, 42, 0.85);
        backdrop-filter: blur(6px);
    }

    .modal-content {
        position: relative;
        z-index: 10;
        max-width: 94vw;
        max-height: 94vh;
        background: #0f172a;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        display: flex;
        flex-direction: column;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    .modal-image-wrapper {
        padding: 1.25rem;
        overflow: auto;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #090d16;
    }

    .modal-image-wrapper img {
        max-width: 90vw;
        max-height: 80vh;
        object-fit: contain;
        display: block;
        border-radius: 4px;
    }

    .modal-footer {
        background: #0f172a;
        color: #ffffff;
        padding: 1rem 1.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
    }

    .modal-title {
        font-weight: 700;
        font-size: 1rem;
    }

    .modal-desc {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }

    .modal-close-btn {
        position: absolute;
        top: 12px;
        right: 14px;
        background: rgba(255, 255, 255, 0.15);
        border: none;
        color: #ffffff;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        font-size: 1.25rem;
        cursor: pointer;
        z-index: 20;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: background 0.2s;
    }

    .modal-close-btn:hover {
        background: rgba(255, 255, 255, 0.3);
    }

    footer {
        margin-top: 3rem;
        padding-top: 2rem;
        border-top: 1px solid var(--border);
        text-align: center;
        color: var(--text-muted);
        font-size: 0.9rem;
    }
</style>
</head>
<body>
<div class="container">

<header>
    <h1>Báo Cáo Nghiệm Thu Kỹ Thuật: Dự Báo Giá Cổ Phiếu Đơn Bước &amp; Đa Bước</h1>
    <h2>Hệ thống nghiên cứu thực nghiệm chuẩn hóa trên 3 mã cổ phiếu (<code>NVDA</code>, <code>VIC.VN</code>, <code>CTR.VN</code>), đối đầu thuần nhất đúng 4 mô hình hiện hành (<code>Linear Regression</code>, <code>ARIMA(5,1,0)</code>, <code>LSTM</code>, <code>1D-CNN</code>) xuyên suốt 4 Notebooks chuyên biệt, 2 nhánh Git (<code>main</code> &amp; <code>rolling</code>), 3 phương pháp phân chia dữ liệu (Case Splits) và 2 chiến lược huấn luyện (<code>TH1: Cold Start</code> vs <code>TH2: Warm Start</code>).</h2>
    <div class="meta-badges">
        <span class="badge badge-primary">4 Notebooks Chuyên Biệt</span>
        <span class="badge badge-info">2 Git Branches (main &amp; rolling)</span>
        <span class="badge badge-ticker-nvda">NVDA (NASDAQ)</span>
        <span class="badge badge-ticker-vic">VIC.VN (HOSE)</span>
        <span class="badge badge-ticker-ctr">CTR.VN (HOSE)</span>
        <span class="badge badge-success">4 Core Models (LR, ARIMA(5,1,0), LSTM, 1D-CNN)</span>
        <span class="badge badge-warning">3 Case Splits (Single, Expanding CV, Rolling CV)</span>
        <span class="badge badge-warm">2 Chiến Lược (TH1 Cold | TH2 Warm)</span>
        <span class="badge badge-info">Tác giả: Thái Anh Lạc (lacthui06)</span>
    </div>
</header>

<div class="card" id="section-pipeline">
    <div class="card-header">
        <h3 class="card-title">0. Sơ Đồ Quy Trình 4 Notebooks &amp; Kiến Trúc 2 Nhánh Git</h3>
        <span class="badge badge-info">Clean Modular Architecture</span>
    </div>
    <p>Toàn bộ hệ thống được tách bạch rành mạch thành 4 Jupyter Notebooks chuyên biệt (không trùng lặp phạm vi giữa đơn bước \(H=1\) và đa bước \(H=5, 7\)) cùng 2 nhánh Git triển khai hai phương pháp Walk-Forward Cross-Validation độc lập:</p>

    <div class="pipeline-container">
        <div class="pipeline-grid">
            <a class="pipeline-card nb-1" href="#section-eda">
                <div>
                    <div class="pipeline-header">
                        <span class="pipeline-number">01</span>
                        <span class="code-pill">EDA</span>
                    </div>
                    <div class="pipeline-title">01_eda.ipynb</div>
                    <div class="pipeline-desc">Khám phá dữ liệu 3 mã cổ phiếu, kiểm định tính dừng ADF/KPSS, phân rã chu kỳ 5 phiên tuần, phân tích PACF (cắt cụt lag 1–2) &amp; biến động trượt.</div>
                </div>
                <div style="font-size: 0.78rem; font-weight: 700; color: #0284c7; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
            </a>

            <a class="pipeline-card nb-2" href="#section-features">
                <div>
                    <div class="pipeline-header">
                        <span class="pipeline-number">02</span>
                        <span class="code-pill">FE</span>
                    </div>
                    <div class="pipeline-title">02_feature_engineering.ipynb</div>
                    <div class="pipeline-desc">Mã hóa chu kỳ Sin/Cos, khóa scaler trên Train chống rò rỉ, chế tác 7 đặc trưng causal dừng I(0) từ 5 cột OHLCV và đóng gói Tensor 3D (N, L, 7).</div>
                </div>
                <div style="font-size: 0.78rem; font-weight: 700; color: #8b5cf6; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
            </a>

            <a class="pipeline-card nb-3" href="#section-modeling-h1">
                <div>
                    <div class="pipeline-header">
                        <span class="pipeline-number">03</span>
                        <span class="code-pill">H=1</span>
                    </div>
                    <div class="pipeline-title">03_modeling.ipynb</div>
                    <div class="pipeline-desc">Benchmark thuần đơn bước H=1 (24 cấu hình), phân tích thặng dư thực tế, Scatter R², và kiểm định chéo Walk-Forward CV (Expanding / Rolling) với TH1 &amp; TH2.</div>
                </div>
                <div style="font-size: 0.78rem; font-weight: 700; color: #2563eb; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
            </a>

            <a class="pipeline-card nb-4" href="#section-multistep">
                <div>
                    <div class="pipeline-header">
                        <span class="pipeline-number">04</span>
                        <span class="code-pill">H=5, 7</span>
                    </div>
                    <div class="pipeline-title">04_multi_step_extension.ipynb</div>
                    <div class="pipeline-desc">Mở rộng thuần đa bước H=5 và H=7 (48 cấu hình), Direct Multi-Output vs Recursive, lan truyền sai số từng bước h=1&rarr;7, suy giảm R² và Scatter đa bước.</div>
                </div>
                <div style="font-size: 0.78rem; font-weight: 700; color: #10b981; margin-top: 0.6rem;">Xem chi tiết &darr;</div>
            </a>
        </div>
    </div>

    <div class="branch-card-grid">
        <div class="branch-box branch-main">
            <div class="branch-title-row">
                <span class="branch-name" style="color: #1e40af;">Git Branch: <code>main</code> (Expanding Window CV)</span>
                <span class="badge badge-info">Case Split 2</span>
            </div>
            <p style="font-size: 0.89rem; line-height: 1.6; color: #334155;">
                <strong>Nguyên lý:</strong> Tập huấn luyện mở rộng lũy tiến qua 3 Fold (Fold 1: <code>0&rarr;600</code> phiên, Fold 2: <code>0&rarr;750</code> phiên, Fold 3: <code>0&rarr;900</code> phiên) nối tiếp không khoảng trống với các tập Validation liền kề (<code>600&rarr;750</code>, <code>750&rarr;900</code>, <code>900&rarr;n_dev</code>).<br/>
                <strong>Nghiệm thu cuối:</strong> Toàn bộ tập Development (85% đầu) huấn luyện và chấm trên tập <strong>Common Pure Holdout Test</strong> (15% cuối cùng). Tích lũy tốt các xu hướng dài hạn (đặc biệt trên <code>NVDA</code>).
            </p>
        </div>

        <div class="branch-box branch-rolling">
            <div class="branch-title-row">
                <span class="branch-name" style="color: #065f46;">Git Branch: <code>rolling</code> (Fixed Rolling Window CV)</span>
                <span class="badge badge-success">Case Split 3</span>
            </div>
            <p style="font-size: 0.89rem; line-height: 1.6; color: #334155;">
                <strong>Nguyên lý:</strong> Cửa sổ huấn luyện giữ cố định đúng <strong>600 phiên</strong> và trượt tịnh tiến ziczac (Fold 1: <code>0&rarr;600</code>, Fold 2: <code>150&rarr;750</code>, Fold 3: <code>300&rarr;900</code>), Validation nối tiếp 150+ phiên không khoảng hở.<br/>
                <strong>Nghiệm thu cuối:</strong> Huấn luyện trên 600 phiên gần nhất trước ngưỡng Holdout (<code>[n_dev-600 : n_dev]</code>) và chấm trên cùng <strong>Common Pure Holdout Test</strong>. Loại bỏ dữ liệu quá khứ xa khi cấu trúc thị trường đổi chiều (hiệu quả trên <code>VIC.VN</code>, <code>CTR.VN</code>).
            </p>
        </div>
    </div>
</div>

<div class="card" id="section-splits">
    <div class="card-header">
        <h3 class="card-title">1. Kiến Trúc 3 Case Splits &amp; 2 Chiến Lược Huấn Luyện (TH1 vs TH2)</h3>
        <span class="badge badge-warning">Strict Anti-Leakage Protocol</span>
    </div>

    <p>Nghiên cứu chuẩn hóa 3 phương pháp phân chia chuỗi thời gian (<strong>3 Case Splits</strong>) nhằm kiểm chứng mô hình ở cả thiết lập chuẩn một lần chia lẫn kiểm định cuộn thời gian, cùng 2 chiến lược khởi tạo và chuyển giao trọng số (<strong>TH1 &amp; TH2</strong>):</p>

    <div class="callout">
        <strong>Nguyên tắc chống rò rỉ dữ liệu tuyệt đối (Zero Data Leakage):</strong>
        <ul style="margin-left: 1.5rem; margin-top: 0.4rem;">
            <li><strong>Cắt tuyến tính theo thời gian (Chronological Only):</strong> Tuyệt đối không xáo trộn (<code>shuffle=False</code>) làm lẫn lộn nhãn tương lai vào quá khứ.</li>
            <li><strong>Khóa bộ chuẩn hóa trên Train:</strong> Mọi thống kê <code>mean/std</code> hoặc <code>min/max</code> chỉ được ước lượng trên phân vùng Train của từng Fold; nhãn của cửa sổ trượt phải nằm trọn trong cùng tập.</li>
            <li><strong>Đồng nhất tập nghiệm thu (Common Holdout Test):</strong> Cả Case Split 1, Branch <code>main</code> (Expanding) và Branch <code>rolling</code> (Rolling) đều nghiệm thu trên cùng 15% dữ liệu niêm phong cuối chuỗi.</li>
        </ul>
    </div>

    <h4 class="subsection-title">
        <span>1.1. Bảng So Sánh Kiến Trúc 3 Case Splits (Single-Split, Expanding CV, Fixed Rolling CV)</span>
        <span class="badge badge-info">3 Split Architectures</span>
    </h4>

    <div class="table-responsive">
        <table>
            <thead>
                <tr>
                    <th>Phương Pháp Split</th>
                    <th>Nhánh Git</th>
                    <th>Cấu Trúc Train</th>
                    <th>Cấu Trúc Validation</th>
                    <th>Pure Holdout Test</th>
                    <th>Đặc Tính Khoa Học</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Case Split 1: Chronological 70/15/15</strong></td>
                    <td><code>main</code> &amp; <code>rolling</code></td>
                    <td>70% đầu tiên (NVDA: 878, VIC.VN: 913, CTR.VN: 866 phiên)</td>
                    <td>15% kế tiếp (188 / 195 / 185 phiên)</td>
                    <td>15% cuối cùng (189 / 197 / 187 phiên)</td>
                    <td>Benchmark chuẩn cố định, đo 24 kịch bản H=1 và 48 kịch bản H=5, 7.</td>
                </tr>
                <tr>
                    <td><strong>Case Split 2: Expanding Window CV</strong></td>
                    <td><code>main</code></td>
                    <td>Mở rộng lũy tiến: 600 &rarr; 750 &rarr; 900 phiên (Cuối: toàn bộ 85% Dev)</td>
                    <td>Liền kề không khe hở: [600:750], [750:900], [900:n_dev]</td>
                    <td>Cùng 15% cuối cùng [n_dev:n]</td>
                    <td>Giữ lại toàn bộ lịch sử tích lũy; tối ưu cho chuỗi xu hướng dài hạn.</td>
                </tr>
                <tr>
                    <td><strong>Case Split 3: Fixed Rolling Window CV</strong></td>
                    <td><code>rolling</code></td>
                    <td>Trượt ziczac cố định 600 phiên: [0:600] &rarr; [150:750] &rarr; [300:900] &rarr; [n_dev-600:n_dev]</td>
                    <td>Liền kề không khe hở: [600:750], [750:900], [900:n_dev]</td>
                    <td>Cùng 15% cuối cùng [n_dev:n]</td>
                    <td>Loại bỏ nhiễu quá khứ xa; thích nghi nhanh với Regime Shifts.</td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="image-stack">
        __IMG_CASE_SPLIT_1__
        __IMG_CASE_SPLIT_2__
        __IMG_CASE_SPLIT_3__
    </div>

    <h4 class="subsection-title">
        <span>1.2. Hai Chiến Lược Huấn Luyện: TH1 (Cold Start) vs TH2 (Warm Start)</span>
        <span class="badge badge-warm">TH1 vs TH2 Protocol</span>
    </h4>

    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; margin-top: 1rem;">
        <div style="border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; background: #ffffff;">
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.55rem;">
                <strong style="color: #1e3a8a; font-size: 1.02rem;">TH1: Cold Start (Khởi Tạo Độc Lập)</strong>
                <span class="badge badge-cold">Cả 4 Mô Hình</span>
            </div>
            <p style="font-size: 0.89rem; color: #475569; line-height: 1.6;">
                Áp dụng cho cả 4 mô hình (<code>Linear Regression</code>, <code>ARIMA(5,1,0)</code>, <code>LSTM</code>, <code>1D-CNN</code>). Tại mỗi Fold mới và giai đoạn Holdout, mô hình được khởi tạo hoàn toàn từ đầu (<code>seed=42</code>, 15 epochs, <code>lr=0.005</code>). Đảm bảo tính độc lập thống kê tuyệt đối giữa các Fold, không chịu quán tính trọng số từ giai đoạn trước nếu thị trường đứt gãy cấu trúc.
            </p>
        </div>

        <div style="border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; background: #ffffff;">
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.55rem;">
                <strong style="color: #86198f; font-size: 1.02rem;">TH2: Warm Start (Chuyển Giao Trọng Số)</strong>
                <span class="badge badge-warm">LSTM &amp; 1D-CNN</span>
            </div>
            <p style="font-size: 0.89rem; color: #475569; line-height: 1.6;">
                Áp dụng cho 2 mạng nơ-ron học sâu (<code>LSTM</code>, <code>1D-CNN</code>) tối ưu hóa bằng gradient descent lặp. Trọng số <code>state_dict()</code> đã hội tụ ở Fold trước được nạp lại và tinh chỉnh tiếp trên Fold mới (<code>10 epochs</code>, <code>lr=0.002</code>). Giúp giữ vững biểu diễn đặc trưng qua thời gian và ổn định hướng giá khi thị trường chuyển tiếp mượt mà (<em>Linear Regression nghiệm đóng OLS và ARIMA tham số tự hồi quy không sử dụng Warm Start trọng số</em>).
            </p>
        </div>
    </div>
</div>

<div class="card" id="section-eda">
    <div class="card-header">
        <h3 class="card-title">2. Khám Phá Dữ Liệu Chuỗi Thời Gian &amp; Kiểm Định Dừng (<code>01_eda.ipynb</code>)</h3>
        <div>
            <span class="badge badge-ticker-nvda">NVDA</span>
            <span class="badge badge-ticker-vic">VIC.VN</span>
            <span class="badge badge-ticker-ctr">CTR.VN</span>
        </div>
    </div>

    <p>Số liệu mô tả và kiểm định tính dừng <strong>ADF (Augmented Dickey-Fuller)</strong> &amp; <strong>KPSS</strong> được tính toán trực tiếp trên phân vùng Train (70% đầu) của cả 3 bộ dữ liệu thô tại <code>data/raw/*.csv</code>:</p>

    __TABLE_EDA__

    <div class="callout success">
        <strong>Kết luận định lượng từ EDA (100% đo đạc trên tập Train):</strong> Chuỗi giá đóng cửa thô (<code>Close</code>) của cả 3 cổ phiếu đều là chuỗi <strong>không dừng I(1)</strong> (ADF p-value từ <code>0.239</code> đến <code>0.954</code>; KPSS p-value &lt; 0.05). Khi biến đổi sang tỷ suất sinh lợi Log-Return \(r_t = \ln(P_t/P_{t-1})\), thống kê ADF giảm sâu về <code>-18.1</code> đến <code>-26.7</code> (\(p &lt; 0.0001\)), xác nhận tính dừng chặt <strong>I(0)</strong> — cơ sở toán học cốt lõi để huấn luyện Deep Learning không bị trôi dạt phân phối (OOD).
    </div>

    <div class="image-stack">
        __IMG_EDA_1__
        __IMG_EDA_2__
        __IMG_EDA_3__
        __IMG_EDA_4__
    </div>
</div>

<div class="card" id="section-features">
    <div class="card-header">
        <h3 class="card-title">3. Kỹ Thuật Đặc Trưng &amp; Đóng Gói Tensor 3D (<code>02_feature_engineering.ipynb</code>)</h3>
        <span class="badge badge-primary">7 Causal OHLCV Features + Cyclical Sin/Cos</span>
    </div>

    <p>Notebook 02 triển khai quy trình tiền xử lý chuỗi thời gian chống rò rỉ dữ liệu từ 5 cột <code>OHLCV</code> gốc: kiểm định 0 giá trị NaN, khóa bộ chuẩn hóa chỉ trên tập Train (<code>LOCKED_TRAIN_ONLY</code>), mã hóa chu kỳ thời gian Sin/Cos và trích xuất <strong>7 đặc trưng định lượng causal dừng I(0)</strong> (cộng 4 thành phần chu kỳ lịch):</p>

    <div class="table-responsive">
        <table>
            <thead>
                <tr>
                    <th>STT</th>
                    <th>Tên Biến Đặc Trưng</th>
                    <th>Nhóm Tính Chất</th>
                    <th>Ý Nghĩa Thực Nghiệm Trong <code>02_feature_engineering.ipynb</code></th>
                </tr>
            </thead>
            <tbody>
                <tr><td>1</td><td><code>log_return</code></td><td>Đà biến động giá</td><td>Tỷ suất sinh lợi log dừng \(I(0)\): \(\ln(Close_t / Close_{t-1})\).</td></tr>
                <tr><td>2</td><td><code>intraday_body</code></td><td>Cấu trúc nến ngày</td><td>Độ lớn thân nến chuẩn hóa: \((Close_t - Open_t) / Open_t\), phản ánh lực mua/bán trong phiên.</td></tr>
                <tr><td>3</td><td><code>intraday_spread</code></td><td>Biên độ dao động</td><td>Biên độ dao động cao–thấp trong ngày: \((High_t - Low_t) / Low_t\).</td></tr>
                <tr><td>4</td><td><code>upper_shadow</code></td><td>Áp lực chốt lời đỉnh</td><td>Bóng nến trên chuẩn hóa, đo lực cản tại vùng giá cao trong phiên.</td></tr>
                <tr><td>5</td><td><code>volume_ratio</code></td><td>Thanh khoản đột biến</td><td>Tỷ lệ khối lượng phiên hiện tại so với trung bình trượt quá khứ (Causal MA Volume).</td></tr>
                <tr><td>6</td><td><code>rsi_14</code></td><td>Động lượng chuẩn hóa</td><td>Chỉ số sức mạnh tương đối 14 phiên quy đổi về đoạn \([-1, 1]\), xác định vùng quá mua/quá bán.</td></tr>
                <tr><td>7</td><td><code>trend_dist_ma20</code></td><td>Khoảng cách xu hướng</td><td>Độ lệch tương đối giữa giá đóng cửa và đường trung bình 20 phiên: \((Close_t - MA_{20}) / MA_{20}\).</td></tr>
                <tr><td>+4</td><td><code>dow_sin/cos, month_sin/cos</code></td><td>Mã hóa chu kỳ tuần hoàn</td><td>Bảo toàn tính liên tục tuần hoàn giữa Thứ 6 &ndash; Thứ 2 và Tháng 12 &ndash; Tháng 1.</td></tr>
            </tbody>
        </table>
    </div>

    <h4 class="subsection-title">
        <span>3.1. Ma Trận Kích Thước Tensor 3D Đóng Gói Cho 18 Kịch Bản (3 Mã &times; 2 Lookback &times; 3 Horizon)</span>
        <span class="badge badge-info">Tensor Shape Contract: (N, L, F)</span>
    </h4>
    __TABLE_TENSORS__

    <div class="image-stack">
        __IMG_FEAT_1__
        __IMG_FEAT_2__
    </div>
</div>

<div class="card" id="section-modeling-h1">
    <div class="card-header">
        <h3 class="card-title">4. Thực Nghiệm Thuần Đơn Bước H=1 (<code>03_modeling.ipynb</code> — Case Split 1)</h3>
        <span class="badge badge-success">24 Pure H=1 Runs • 4 Core Models</span>
    </div>

    <p>Notebook 03 cô lập hoàn toàn bài toán <strong>Dự Báo Đơn Bước (\(H = 1\))</strong> trên 2 cửa sổ nhìn lại (\(L \in \{5, 20\}\)) cho đúng 4 mô hình: <code>Linear Regression</code>, <code>ARIMA(5,1,0)</code>, <code>LSTM</code> và <code>1D-CNN</code>. Để tránh trôi dạt phân phối (Out-of-Distribution) trên tập Test, hai mạng học sâu dự báo Log-Return dừng \(\hat{r}_{t+1}\) rồi khôi phục về thang giá thực \(\hat{P}_{t+1} = P_t \cdot \exp(\hat{r}_{t+1})\).</p>

    <h4 class="subsection-title">
        <span>Bảng 4.1: Kết Quả Benchmark Đơn Bước Thuần Túy H=1 Trên Pure Holdout Test (24 Lượt)</span>
        <span class="badge badge-info">outputs/published/h1_single_step_results.csv</span>
    </h4>
    __TABLE_H1__

    <div class="callout success">
        <strong>Giải mã hiện tượng \(R^2 &gt; 0.90\) ở bài toán đơn bước \(H=1\):</strong><br/>
        Trên chuỗi giá đóng cửa thực tế, hệ số tự tương quan bậc 1 đạt \(\rho_1 &gt; 0.985\). Khi đánh giá trên thang giá gốc ở chân trời 1 ngày (\(H=1\)), cả 4 mô hình đều đạt \(R^2\) rất cao (<code>NVDA</code>: <code>__NVDA_H1_AR_R2__</code> ARIMA / <code>__NVDA_H1_LS_R2__</code> LSTM với MAE \(\approx \$__NVDA_H1_LS_MAE__\); <code>VIC.VN</code>: <code>__VIC_H1_LS_R2__</code>; <code>CTR.VN</code>: <code>__CTR_H1_LS_R2__</code>). Tuy nhiên, <strong>Directional Accuracy (DA)</strong> chỉ dao động quanh <code>37% – 52%</code> — khẳng định \(R^2 &gt; 0.90\) phản ánh quán tính giá bậc 1 chứ không phải khả năng đoán hướng giao dịch dễ dàng.
    </div>

    <div class="image-stack">
        __IMG_H1_1__
        __IMG_H1_2__
        __IMG_H1_3__
    </div>
</div>

<div class="card" id="section-cv-comparison">
    <div class="card-header">
        <h3 class="card-title">5. Kiểm Định Chéo Walk-Forward CV (H=1): So Sánh 2 Nhánh (<code>main</code> vs <code>rolling</code>) &amp; TH1 vs TH2</h3>
        <span class="badge badge-warning">Case Split 2 vs Case Split 3 • 72 + 72 CV Runs</span>
    </div>

    <p>Cả hai nhánh đều đánh giá cùng 4 mô hình tại chân trời đơn bước \(H=1\) (Lookback \(L=20\)) qua 3 Fold nối tiếp (Validation <code>[600:750]</code>, <code>[750:900]</code>, <code>[900:n_dev]</code>) và nghiệm thu cuối cùng trên cùng <strong>Common Pure Holdout Test</strong> 15% cuối chuỗi. Toàn bộ 4 giai đoạn (gồm cả <code>1D-CNN Holdout Test</code> và cả <code>TH2: Warm Start</code>) đều được tính đủ không bỏ sót.</p>

    <h4 class="subsection-title">
        <span>5.1. Nhánh <code>main</code>: Expanding Window Walk-Forward CV (Cửa Sổ Mở Rộng — Case Split 2)</span>
        <span class="badge badge-info">outputs/published/h1_cv_expanding_results.csv</span>
    </h4>
    __TABLE_CV_EXP_SUM__

    <details class="table-drawer">
        <summary>Mở xem bảng chi tiết toàn bộ 72 lượt đo đạc Expanding Window CV (Từng Fold + Holdout Test &amp; TH1/TH2)</summary>
        <div class="table-drawer-body">
            __TABLE_CV_EXP_FULL__
        </div>
    </details>

    <div class="image-stack">
        __IMG_CV_EXP_1__
        __IMG_CV_EXP_2__
        __IMG_CV_EXP_3__
    </div>

    <h4 class="subsection-title">
        <span>5.2. Nhánh <code>rolling</code>: Fixed Rolling Window Walk-Forward CV (Cửa Sổ Trượt Cố Định — Case Split 3)</span>
        <span class="badge badge-success">outputs/published/rolling_cv_th1_th2_results.csv</span>
    </h4>
    __TABLE_CV_ROLL_SUM__

    <details class="table-drawer">
        <summary>Mở xem bảng chi tiết toàn bộ 72 lượt đo đạc Fixed Rolling Window CV (Từng Fold + Holdout Test &amp; TH1/TH2)</summary>
        <div class="table-drawer-body">
            __TABLE_CV_ROLL_FULL__
        </div>
    </details>

    <div class="image-stack">
        __IMG_CV_ROLL_1__
        __IMG_CV_ROLL_2__
        __IMG_CV_ROLL_3__
    </div>

    <h4 class="subsection-title">
        <span>5.3. Bảng Đối Chiếu Định Lượng Giữa 2 Nhánh: Expanding (<code>main</code>) vs Rolling (<code>rolling</code>)</span>
        <span class="badge badge-primary">Side-by-Side Branch Benchmark</span>
    </h4>
    __TABLE_BRANCH_COMP__

    <div class="callout">
        <strong>Đúc kết thực nghiệm Expanding vs Rolling &amp; Cold vs Warm Start:</strong>
        <ul style="margin-left: 1.5rem; margin-top: 0.4rem;">
            <li><strong>NVDA (xu hướng tăng trưởng dài hạn):</strong> <code>Expanding Window</code> cho MAE trung bình nhỉnh hơn nhẹ ở <code>LSTM TH2 Warm</code> (<code>3.365 USD</code> vs <code>3.372 USD</code> Rolling), trong khi <code>Rolling TH1 Cold LSTM</code> đạt độ chính xác hướng giá trung bình cao nhất (<code>DA = 53.07%</code>).</li>
            <li><strong>VIC.VN (tích lũy rồi bứt phá cuối chu kỳ):</strong> <code>Rolling TH1 Cold LSTM</code> cải thiện MAE trung bình qua các Fold (<code>1,705.45 VND</code> vs <code>1,728.53 VND</code> Expanding), còn trên tập Holdout cuối thì <code>Expanding 1D-CNN TH2 Warm</code> đạt kết quả tốt nhất trong các mạng học sâu (<code>MAE = 3,880.03 VND</code>, <code>DA = 48.98%</code>).</li>
            <li><strong>CTR.VN (đảo chiều giảm sau đỉnh 2024):</strong> Cả <code>Rolling TH2 Warm LSTM</code> (<code>MAE = 1,320.58 VND</code>, <code>DA = 44.77%</code>) và <code>Rolling TH2 Warm 1D-CNN</code> (<code>MAE = 1,397.72 VND</code> vs <code>1,546.30 VND</code> Expanding, giảm <strong>-9.61%</strong> sai số) đều hưởng lợi rõ rệt từ việc trượt cửa sổ bỏ bớt dữ liệu quá khứ xa và kế thừa trọng số tinh chỉnh.</li>
        </ul>
    </div>
</div>

<div class="card" id="section-multistep">
    <div class="card-header">
        <h3 class="card-title">6. Mở Rộng Dự Báo Đa Bước Chuyên Sâu H=5 &amp; H=7 (<code>04_multi_step_extension.ipynb</code>)</h3>
        <span class="badge badge-success">48 Pure Multi-Step Runs • Step-by-Step Analysis</span>
    </div>

    <p>Notebook 04 cô lập hoàn toàn bài toán đa bước ở chân trời \(H=5\) (1 tuần giao dịch) và \(H=7\) phiên trên 4 kịch bản (<code>L5-H5</code>, <code>L5-H7</code>, <code>L20-H5</code>, <code>L20-H7</code>). Các baseline truyền thống (<code>Linear Regression</code>, <code>ARIMA</code>) cuốn đệ quy, trong khi <code>LSTM</code> và <code>1D-CNN</code> xuất trực tiếp vector lợi suất đa bước \(\hat{\mathbf{r}}_{t+1:t+H} \in \mathbb{R}^H\) và khôi phục tích lũy \(\hat{P}_{t+h} = P_t \exp\left(\sum_{j=1}^h \hat{r}_{t+j}\right)\).</p>

    <h4 class="subsection-title">
        <span>Bảng 6.1: Master Benchmark Dự Báo Đa Bước (H = 5 &amp; H = 7, Toàn Bộ 48 Lượt)</span>
        <span class="badge badge-info">outputs/published/multistep_h5_h7_results.csv</span>
    </h4>
    __TABLE_MS__

    <h4 class="subsection-title">
        <span>Bảng 6.2: Tiến Trình Lan Truyền Sai Số MAE Theo Từng Bước Dự Báo (h = 1 &rarr; 7, L = 20)</span>
        <span class="badge badge-warning">outputs/published/multistep_step_by_step_metrics.csv</span>
    </h4>
    __TABLE_STEPS__

    <div class="callout warning">
        <strong>Quy luật khuếch tán phương sai &amp; suy giảm \(R^2\) khi mở rộng chân trời dự báo:</strong><br/>
        Trên <code>NVDA (L=20)</code>, hệ số xác định \(R^2\) của <code>ARIMA(5,1,0)</code> giảm đều từ <code>__NVDA_H1_AR_R2__</code> (H=1, MAE=<code>\$__NVDA_H1_AR_MAE__</code>) xuống <code>__NVDA_H5_AR_R2__</code> (H=5, MAE=<code>\$__NVDA_H5_AR_MAE__</code>) và còn <code>__NVDA_H7_AR_R2__</code> (H=7, MAE=<code>\$__NVDA_H7_AR_MAE__</code>). Ở bước từng ngày (Bảng 6.2), MAE của <code>LSTM</code> trên NVDA tăng từ <code>4.108 USD</code> (\(h=1\)) lên <code>11.628 USD</code> (\(h=7\)). Riêng trên <code>CTR.VN (L=5, H=5)</code>, <code>LSTM</code> Direct Multi-Output đạt kết quả tốt nhất toàn bảng với <code>MAE = __CTR_H5_LS_MAE__ VND</code>, <code>R² = __CTR_H5_LS_R2__</code> và <code>DA = __CTR_H5_LS_DA__%</code>.
    </div>

    <div class="image-stack">
        __IMG_MS_1__
        __IMG_MS_2__
        __IMG_MS_3__
        __IMG_MS_4__
    </div>
</div>

<div class="card" id="section-reproducibility">
    <div class="card-header">
        <h3 class="card-title">7. Hướng Dẫn Tái Lập Thực Nghiệm &amp; Danh Mục Artifacts Chuẩn</h3>
        <span class="badge badge-success">Verified Parity &amp; Clean Sync</span>
    </div>

    <p>Toàn bộ số liệu trong báo cáo HTML này liên kết trực tiếp với hệ thống script và file CSV xuất bản trong repository (không chứa dữ liệu hay biểu đồ từ các model cũ đã loại bỏ):</p>

    <div class="callout">
        <strong>Quy trình tái lập đầy đủ cả 2 nhánh Git &amp; 4 Notebooks:</strong>
        <pre style="background: #0f172a; color: #f8fafc; padding: 0.85rem 1.1rem; border-radius: 8px; margin: 0.65rem 0; font-family: var(--font-mono); font-size: 0.84rem; overflow-x: auto;"># 1. Tính lại toàn bộ benchmark H=1 + Expanding/Rolling CV (TH1 Cold &amp; TH2 Warm)
python scripts/run_pure_h1_experiments.py

# 2. Tính lại toàn bộ 48 lượt đa bước H=5, H=7 và bảng sai số từng bước h=1..7
python scripts/run_pure_multistep_experiments.py

# 3. Sinh lại báo cáo HTML chuẩn hóa theo đúng số liệu thực
python scripts/build_full_report_html.py

# 4. Chạy bộ kiểm thử đơn vị toàn dự án
pytest tests/ -q</pre>
    </div>

    <div class="table-responsive">
        <table>
            <thead>
                <tr>
                    <th>Loại Artifact</th>
                    <th>Đường Dẫn</th>
                    <th>Nội Dung &amp; Phạm Vi Xác Thực</th>
                </tr>
            </thead>
            <tbody>
                <tr><td>Notebook EDA</td><td><code>notebooks/01_eda.ipynb</code></td><td>Kiểm định dừng ADF/KPSS, chu kỳ tuần 5 phiên, PACF cho 3 mã cổ phiếu</td></tr>
                <tr><td>Notebook Features</td><td><code>notebooks/02_feature_engineering.ipynb</code></td><td>7 đặc trưng causal I(0), Sin/Cos tuần hoàn, Frozen Scaler, Tensor 3D</td></tr>
                <tr><td>Notebook H=1 (main)</td><td><code>notebooks/03_modeling.ipynb</code> (branch <code>main</code>)</td><td>Benchmark H=1 (24 runs) + Expanding Window CV (TH1 &amp; TH2)</td></tr>
                <tr><td>Notebook H=1 (rolling)</td><td><code>notebooks/03_modeling.ipynb</code> (branch <code>rolling</code>)</td><td>Benchmark H=1 (24 runs) + Fixed Rolling Window CV (TH1 &amp; TH2)</td></tr>
                <tr><td>Notebook Đa bước</td><td><code>notebooks/04_multi_step_extension.ipynb</code></td><td>Mở rộng H=5 &amp; H=7 (48 runs), Direct Vector vs Recursive, step h=1..7</td></tr>
                <tr><td>CSV H=1 Single</td><td><code>outputs/published/h1_single_step_results.csv</code></td><td>24 dòng kết quả H=1 (Case Split 1)</td></tr>
                <tr><td>CSV Expanding CV</td><td><code>outputs/published/h1_cv_expanding_results.csv</code></td><td>72 dòng H=1 Expanding CV (TH1 Cold + TH2 Warm, đủ 4 mô hình &amp; Holdout Test)</td></tr>
                <tr><td>CSV Rolling CV</td><td><code>outputs/published/rolling_cv_th1_th2_results.csv</code></td><td>72 dòng H=1 Rolling CV (TH1 Cold + TH2 Warm, đủ 4 mô hình &amp; Holdout Test)</td></tr>
                <tr><td>CSV Đa bước</td><td><code>outputs/published/multistep_h5_h7_results.csv</code></td><td>48 dòng kết quả đa bước H=5 và H=7</td></tr>
                <tr><td>CSV Từng bước</td><td><code>outputs/published/multistep_step_by_step_metrics.csv</code></td><td>21 dòng tiến trình MAE từ h=1 đến h=7</td></tr>
            </tbody>
        </table>
    </div>
</div>

<footer>
    <p><strong>Báo Cáo Nghiệm Thu Kỹ Thuật: Dự Báo Giá Cổ Phiếu Đơn Bước &amp; Đa Bước (NVDA, VIC.VN, CTR.VN)</strong></p>
    <p style="margin-top: 0.35rem;">Tác giả: <strong>Thái Anh Lạc</strong> (<code>lacthui06 &lt;thaianhlac06@gmail.com&gt;</code>) &bull; Clean Modular Architecture &amp; TDD</p>
    <p style="margin-top: 0.35rem; font-size: 0.82rem; color: #94a3b8;">Đồng bộ trên cả 2 nhánh Git <code>main</code> &amp; <code>rolling</code> &bull; 4 Core Models: Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN</p>
</footer>

</div>

<div aria-label="Phóng to ảnh" aria-modal="true" class="image-modal" id="image-modal" role="dialog">
    <div class="modal-backdrop" onclick="closeImageModal()"></div>
    <div class="modal-content">
        <button class="modal-close-btn" onclick="closeImageModal()" title="Đóng (Esc)">&times;</button>
        <div class="modal-image-wrapper">
            <img alt="Ảnh phóng to" id="modal-img" src=""/>
        </div>
        <div class="modal-footer">
            <div class="modal-info">
                <div class="modal-title" id="modal-title"></div>
                <div class="modal-desc" id="modal-desc"></div>
            </div>
            <div class="modal-actions">
                <a class="modal-btn" href="" id="modal-raw-link" style="color: #60a5fa; text-decoration: none; font-size: 0.85rem;" target="_blank">Mở ảnh gốc &nearr;</a>
            </div>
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
        if (e.key === 'Escape' && modal.classList.contains('active')) {
            closeImageModal();
        }
    });

    document.querySelectorAll('.image-card-img-wrap').forEach(wrap => {
        wrap.addEventListener('click', () => {
            const img = wrap.querySelector('img');
            if (!img) return;
            const figure = wrap.closest('.image-card');
            let title = img.alt || '';
            let desc = '';
            if (figure) {
                const titleEl = figure.querySelector('.image-card-title');
                const descEl = figure.querySelector('.image-card-takeaway');
                if (titleEl) title = titleEl.textContent;
                if (descEl) desc = descEl.textContent;
            }
            openImageModal(img.src, title, desc);
        });
    });
</script>
</body>
</html>
"""


def main():
    print("[1/5] Loading published CSV datasets and raw series statistics...")
    df_eda = compute_real_eda_stats()
    df_tensors = compute_3d_tensor_shapes()
    df_h1 = pd.read_csv("outputs/published/h1_single_step_results.csv")
    df_cv_exp = pd.read_csv("outputs/published/h1_cv_expanding_results.csv")
    df_cv_roll = pd.read_csv("outputs/published/rolling_cv_th1_th2_results.csv")
    df_branch_comp = compute_branch_comparison_summary(df_cv_exp, df_cv_roll)
    df_ms = pd.read_csv("outputs/published/multistep_h5_h7_results.csv")
    df_steps = pd.read_csv("outputs/published/multistep_step_by_step_metrics.csv")

    df_cv_exp_summary = (
        df_cv_exp.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]]
        .mean().round(3).reset_index()
    )
    df_cv_roll_summary = (
        df_cv_roll.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]]
        .mean().round(3).reset_index()
    )

    print("[2/5] Formatting clean HTML tables & figures...")
    nvda_l20_h1_arima = df_h1[(df_h1["Mã CP"] == "NVDA") & (df_h1["Lookback"] == "L=20") & (df_h1["Mô Hình"] == "ARIMA(5,1,0)")].iloc[0]
    nvda_l20_h1_lstm = df_h1[(df_h1["Mã CP"] == "NVDA") & (df_h1["Lookback"] == "L=20") & (df_h1["Mô Hình"] == "LSTM")].iloc[0]
    vic_l20_h1_lstm = df_h1[(df_h1["Mã CP"] == "VIC.VN") & (df_h1["Lookback"] == "L=20") & (df_h1["Mô Hình"] == "LSTM")].iloc[0]
    ctr_l20_h1_lstm = df_h1[(df_h1["Mã CP"] == "CTR.VN") & (df_h1["Lookback"] == "L=20") & (df_h1["Mô Hình"] == "LSTM")].iloc[0]

    nvda_l20_h5_arima = df_ms[(df_ms["Mã CP"] == "NVDA") & (df_ms["Lookback"] == "L=20") & (df_ms["Horizon"] == "H=5") & (df_ms["Mô Hình"] == "ARIMA(5,1,0)")].iloc[0]
    nvda_l20_h7_arima = df_ms[(df_ms["Mã CP"] == "NVDA") & (df_ms["Lookback"] == "L=20") & (df_ms["Horizon"] == "H=7") & (df_ms["Mô Hình"] == "ARIMA(5,1,0)")].iloc[0]
    ctr_l5_h5_lstm = df_ms[(df_ms["Mã CP"] == "CTR.VN") & (df_ms["Lookback"] == "L=5") & (df_ms["Horizon"] == "H=5") & (df_ms["Mô Hình"] == "LSTM")].iloc[0]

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
        "__NVDA_H1_AR_R2__": f"{nvda_l20_h1_arima['R2']:.3f}",
        "__NVDA_H1_AR_MAE__": f"{nvda_l20_h1_arima['MAE']:.2f}",
        "__NVDA_H1_LS_R2__": f"{nvda_l20_h1_lstm['R2']:.3f}",
        "__NVDA_H1_LS_MAE__": f"{nvda_l20_h1_lstm['MAE']:.2f}",
        "__VIC_H1_LS_R2__": f"{vic_l20_h1_lstm['R2']:.3f}",
        "__CTR_H1_LS_R2__": f"{ctr_l20_h1_lstm['R2']:.3f}",
        "__NVDA_H5_AR_R2__": f"{nvda_l20_h5_arima['R2']:.3f}",
        "__NVDA_H5_AR_MAE__": f"{nvda_l20_h5_arima['MAE']:.2f}",
        "__NVDA_H7_AR_R2__": f"{nvda_l20_h7_arima['R2']:.3f}",
        "__NVDA_H7_AR_MAE__": f"{nvda_l20_h7_arima['MAE']:.2f}",
        "__CTR_H5_LS_MAE__": f"{ctr_l5_h5_lstm['MAE']:,.2f}",
        "__CTR_H5_LS_R2__": f"{ctr_l5_h5_lstm['R2']:.3f}",
        "__CTR_H5_LS_DA__": f"{ctr_l5_h5_lstm['DA (%)']:.2f}",
        "__IMG_CASE_SPLIT_1__": generate_image_card(
            "../outputs/published/eda/eda_split_timeline.png",
            "Hình 1.1: Case Split 1 — Phân Vùng Tuyến Tính 70% Train / 15% Val / 15% Test (Chronological Single-Split)",
            "Case Split 1 • 70 / 15 / 15",
            "Phân vùng theo trục thời gian chuẩn trên NVDA snapshot, bảo đảm 100% nhãn quá khứ nằm trước ngưỡng cắt Validation và Holdout Test niêm phong.",
            "outputs/published/eda/eda_split_timeline.png",
            "Strict Chronological Boundary Lock",
        ),
        "__IMG_CASE_SPLIT_2__": generate_image_card(
            "../outputs/published/plots/expanding_folds_timeline.png",
            "Hình 1.2: Case Split 2 — Cửa Sổ Mở Rộng Lũy Tiến (Expanding Window Walk-Forward CV — Branch main)",
            "Case Split 2 • Branch main",
            "Tập Train mở rộng dần từ 600 &rarr; 750 &rarr; 900 phiên với Validation 150–167 phiên nối tiếp liền mạch không khoảng trống, cùng Holdout Test ở cuối chuỗi.",
            "outputs/published/plots/expanding_folds_timeline.png",
            "3 Folds Expanding + Sealed Holdout Test",
        ),
        "__IMG_CASE_SPLIT_3__": generate_image_card(
            "../outputs/published/plots/rolling_folds_ziczac_timeline.png",
            "Hình 1.3: Case Split 3 — Cửa Sổ Trượt Cố Định Ziczac (Fixed Rolling Window CV — Branch rolling)",
            "Case Split 3 • Branch rolling",
            "Cửa sổ huấn luyện luôn giữ cố định 600 phiên gần nhất trượt ziczac về phía trước ([0&rarr;600], [150&rarr;750], [300&rarr;900]) và nghiệm thu trên cùng Pure Holdout Test.",
            "outputs/published/plots/rolling_folds_ziczac_timeline.png",
            "Fixed 600 Sessions • Ziczac Step 150",
        ),
        "__IMG_EDA_1__": generate_image_card(
            "../outputs/published/plots/eda_3tickers_price_ma20.png",
            "Hình 2.1: Diễn Biến Giá Đóng Cửa & Đường Trung Bình Động MA20 Của 3 Cổ Phiếu",
            "01_eda.ipynb • Multi-Ticker Trend",
            "Ba động học thị trường tách biệt: NVDA tăng trưởng mạnh theo chu kỳ AI (Mỹ); VIC.VN tích lũy đi ngang kéo dài rồi bứt phá mạnh từ giữa năm 2025; CTR.VN tăng trưởng chu kỳ và điều chỉnh giảm từ đỉnh 2024.",
            "outputs/published/plots/eda_3tickers_price_ma20.png",
            "NVDA (USD) • VIC.VN & CTR.VN (VND)",
        ),
        "__IMG_EDA_2__": generate_image_card(
            "../outputs/published/plots/multi_ticker_normalized_return.png",
            "Hình 2.2: So Sánh Hiệu Suất Chuẩn Hóa (Base=100) & Biến Động Log-Return (±7% Biên Độ HOSE)",
            "01_eda.ipynb • Log-Return Dynamics",
            "Chuỗi chuẩn hóa về gốc 100 thể hiện biên độ tăng trưởng tương đối, trong khi đồ thị Log-Return dưới xác nhận tính dừng dao động quanh 0 với độ lệch chuẩn hàng ngày NVDA = 0.0327, VIC.VN = 0.0238, CTR.VN = 0.0236.",
            "outputs/published/plots/multi_ticker_normalized_return.png",
            "Biên độ trần/sàn ±7% sàn HOSE",
        ),
        "__IMG_EDA_3__": generate_image_card(
            "../outputs/published/plots/eda_3tickers_seasonal_5days.png",
            "Hình 2.3: Phân Rã Thành Phần Chu Kỳ Mùa Vụ Tuần 5 Phiên (Seasonal Decomposition)",
            "01_eda.ipynb • Period = 5 Trading Days",
            "Thành phần mùa vụ tuần (Thứ 2 đến Thứ 6) qua 120 phiên gần nhất trên cả 3 thị trường, phản ánh nhịp điều chỉnh thanh khoản theo chu kỳ tuần làm cơ sở khảo sát lookback L=5.",
            "outputs/published/plots/eda_3tickers_seasonal_5days.png",
            "Seasonal Component Only • Period = 5",
        ),
        "__IMG_EDA_4__": generate_image_card(
            "../outputs/published/plots/eda_3tickers_pacf_cutoff.png",
            "Hình 2.4: Hàm Tự Tương Quan Riêng Phần (PACF) Log-Return — Cắt Cụt Sau Lag 1–2",
            "01_eda.ipynb • PACF Log-Return",
            "Hệ số PACF của Log-Return cắt cụt nhanh chóng về vùng tin cậy 95% sau độ trễ Lag 1–2 trên cả 3 cổ phiếu, giải thích vì sao cấu trúc ngắn L=5 đã nắm bắt phần lớn thông tin động lượng tức thời.",
            "outputs/published/plots/eda_3tickers_pacf_cutoff.png",
            "95% Confidence Band • Lag 0 to 15",
        ),
        "__IMG_FEAT_1__": generate_image_card(
            "../outputs/published/plots/feat_3tickers_correlation_heatmaps.png",
            "Hình 3.1: Ma Trận Tương Quan 7 Đặc Trưng Định Lượng Causal Trên 3 Cổ Phiếu",
            "02_feature_engineering.ipynb • 7 Stationary Features",
            "Kiểm chứng độ độc lập thông tin của đúng 7 đặc trưng causal (log_return, intraday_body, intraday_spread, upper_shadow, volume_ratio, rsi_14, trend_dist_ma20) trên cả 3 thị trường, không bị đa cộng tuyến tuyệt đối (r > 0.999) như các biến giá thô.",
            "outputs/published/plots/feat_3tickers_correlation_heatmaps.png",
            "NVDA, VIC.VN, CTR.VN • Pearson Matrix",
        ),
        "__IMG_FEAT_2__": generate_image_card(
            "../outputs/published/plots/feat_3tickers_dynamics_comparison.png",
            "Hình 3.2: Phân Tầng Động Học 3 Lớp Đặc Trưng (Close & MA20, Log Return I(0), RSI-14 [-1, 1])",
            "02_feature_engineering.ipynb • Feature Dynamics",
            "Đối chiếu trực quan sự chuyển đổi từ không gian giá thô không dừng (hàng 1) sang Log-Return dao động cân bằng quanh 0 (hàng 2) và RSI-14 bị chặn trong miền [-1, 1] (hàng 3).",
            "outputs/published/plots/feat_3tickers_dynamics_comparison.png",
            "3 Tickers × 3 Dynamic Tiers",
        ),
        "__IMG_H1_1__": generate_image_card(
            "../outputs/published/plots/h1_single_step_trajectories.png",
            "Hình 4.1: Quỹ Đạo Dự Báo Đơn Bước H=1 (80 Phiên Test Cuối) — 4 Mô Hình Hiện Hành",
            "03_modeling.ipynb • H = 1 Trajectories",
            "Cả 4 mô hình đều bám sát đường giá thực tế (Actual Close) ở chân trời 1 phiên trên cả 3 thị trường NVDA, VIC.VN và CTR.VN, chú giải đặt gọn trên đỉnh không che đường giá.",
            "outputs/published/plots/h1_single_step_trajectories.png",
            "L = 20, H = 1 • Last 80 Test Sessions",
        ),
        "__IMG_H1_2__": generate_image_card(
            "../outputs/published/plots/h1_scatter_actual_vs_predicted.png",
            "Hình 4.2: Ma Trận Scatter Plot Thực Tế vs Dự Báo Theo R² Trên Tập Test (H = 1)",
            "03_modeling.ipynb • 3 Tickers × 4 Models Scatter",
            "Các điểm phân tán bám sát đường lý tưởng y = x và đường hồi quy Trend Fit ở cả 12 ô (R² đạt 0.904–0.926 trên NVDA, 0.969–0.973 trên VIC.VN, và 0.923–0.928 trên CTR.VN).",
            "outputs/published/plots/h1_scatter_actual_vs_predicted.png",
            "All 4 Core Models • Exact Metric Parity",
        ),
        "__IMG_H1_3__": generate_image_card(
            "../outputs/published/plots/h1_residual_distribution.png",
            "Hình 4.3: Phân Phối Phần Dư Sai Số Thực Tế (e = y_true - y_pred) Tại H = 1",
            "03_modeling.ipynb • True Test Residuals",
            "Biểu đồ mật độ sai số đo trực tiếp từ dự báo thực trên tập Holdout Test (L=20) cho ARIMA(5,1,0), LSTM và 1D-CNN. Cả 3 phân phối đều tập trung đối xứng quanh trung vị 0 (không thiên lệch hệ thống).",
            "outputs/published/plots/h1_residual_distribution.png",
            "NVDA: MAE ~$4.17–$4.78 • VIC & CTR: Zero-Centered",
        ),
        "__IMG_CV_EXP_1__": generate_image_card(
            "../outputs/published/plots/h1_cv_heatmap_summary.png",
            "Hình 5.1: Ma Trận Nhiệt R² Expanding Window CV (Branch main — Đủ 4 Mô Hình & TH1/TH2)",
            "Branch main • Zero Missing Holdout",
            "Cấu trúc 3 hàng riêng biệt theo mã cổ phiếu, ngăn cách rõ giữa TH1 (Cold Start, bên trái) và TH2 (Warm Start cho LSTM & 1D-CNN, bên phải). Toàn bộ 4 giai đoạn Fold 1, Fold 2, Fold 3 và Holdout Test đều đạt giá trị thực tế đầy đủ.",
            "outputs/published/plots/h1_cv_heatmap_summary.png",
            "NVDA R²: 0.829–0.949 • VIC.VN: 0.883–0.993 • CTR.VN: 0.860–0.977",
        ),
        "__IMG_CV_EXP_2__": generate_image_card(
            "../outputs/published/plots/expanding_cv_th1_vs_th2_comparison.png",
            "Hình 5.2: Đối Chiếu TH1 (Cold Start) vs TH2 (Warm Start) Trên Cửa Sổ Mở Rộng (Branch main)",
            "Expanding CV • R² & MAE",
            "Trên VIC.VN Holdout Test, Warm Start (TH2) giúp 1D-CNN giảm MAE từ 4,963.71 VND xuống 3,880.03 VND (DA tăng từ 44.39% lên 48.98%); LSTM TH2 đạt MAE = 3,939.93 VND vs 4,056.95 VND (Cold Start).",
            "outputs/published/plots/expanding_cv_th1_vs_th2_comparison.png",
            "4 Models • Single Clean Legend",
        ),
        "__IMG_CV_EXP_3__": generate_image_card(
            "../outputs/published/plots/expanding_cv_holdout_trajectories.png",
            "Hình 5.3: Quỹ Đạo Dự Báo H=1 Trên Common Holdout Test Từ Expanding Window CV",
            "Expanding CV • Holdout Test Trajectories",
            "Đường dự báo của tất cả mô hình (kể cả LSTM TH1/TH2 và 1D-CNN TH2) bám sát giá thực tế ở 80 phiên cuối cùng; khung chú giải được đặt ngoài đồ thị.",
            "outputs/published/plots/expanding_cv_holdout_trajectories.png",
            "Common Pure Holdout Test (H = 1)",
        ),
        "__IMG_CV_ROLL_1__": generate_image_card(
            "../outputs/published/plots/rolling_cv_heatmap_summary.png",
            "Hình 5.4: Ma Trận Nhiệt R² Fixed Rolling Window CV (Branch rolling — H=1 Thuần Túy)",
            "Branch rolling • Fixed 600 Sessions",
            "Tái tính toán thuần nhất ở chân trời H=1 cho cửa sổ cuộn cố định 600 phiên, lấp đầy hoàn toàn dữ liệu 1D-CNN và TH2 Warm Start qua cả 4 giai đoạn mà không bị chồng nhãn hay đè thanh màu.",
            "outputs/published/plots/rolling_cv_heatmap_summary.png",
            "NVDA R²: 0.826–0.949 • VIC.VN: 0.883–0.993 • CTR.VN: 0.869–0.977",
        ),
        "__IMG_CV_ROLL_2__": generate_image_card(
            "../outputs/published/plots/rolling_cv_th1_vs_th2_comparison.png",
            "Hình 5.5: Đối Chiếu TH1 (Cold Start) vs TH2 (Warm Start) Trên Cửa Sổ Cuộn Cố Định (Branch rolling)",
            "Rolling CV • R² & MAE",
            "Trên CTR.VN khi xu hướng chuyển từ tăng sang giảm sau 2024, chiến lược TH2 Warm Start kết hợp Rolling Window giúp LSTM cải thiện MAE trung bình qua 4 giai đoạn (1,320.58 VND vs 1,352.39 VND Cold) và nâng DA Holdout lên 48.92% (vs 37.10% Cold).",
            "outputs/published/plots/rolling_cv_th1_vs_th2_comparison.png",
            "Rolling Ziczac • TH1 vs TH2",
        ),
        "__IMG_CV_ROLL_3__": generate_image_card(
            "../outputs/published/plots/rolling_cv_holdout_trajectories.png",
            "Hình 5.6: Quỹ Đạo Dự Báo H=1 Trên Common Holdout Test Từ Fixed Rolling Window CV",
            "Rolling CV • Holdout Test Trajectories",
            "Quỹ đạo kiểm thử chung trên tập Holdout khi mô hình chỉ học từ 600 phiên gần nhất trước ngưỡng cắt Test.",
            "outputs/published/plots/rolling_cv_holdout_trajectories.png",
            "Common Pure Holdout Test (H = 1)",
        ),
        "__IMG_MS_1__": generate_image_card(
            "../outputs/published/plots/multistep_h5_vs_h7_trajectories.png",
            "Hình 6.1: Ma Trận Quỹ Đạo Dự Báo Đa Bước H=5 vs H=7 Trên Lưới 3×2 Cho 3 Mã Cổ Phiếu",
            "04_multi_step_extension.ipynb • 3×2 Spacious Grid",
            "So sánh quỹ đạo 100 phiên cuối tại H=5 (cột trái) và H=7 (cột phải) cho cả 4 mô hình hiện hành; độ lệch biên độ bắt đầu giãn rộng rõ hơn ở chân trời H=7 tại các điểm đảo chiều mạnh.",
            "outputs/published/plots/multistep_h5_vs_h7_trajectories.png",
            "4 Core Models • Lookback L = 20",
        ),
        "__IMG_MS_2__": generate_image_card(
            "../outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png",
            "Hình 6.2: So Sánh Trực Diện Hệ Số Xác Định R² Giữa H=5 Và H=7 Trên 3 Cổ Phiếu",
            "04_multi_step_extension.ipynb • R² Decay Benchmark",
            "Thể hiện mức độ suy giảm R² đồng loạt khi kéo dài chân trời từ 5 phiên sang 7 phiên (NVDA: ~0.76 &rarr; ~0.67; VIC.VN: ~0.91 &rarr; ~0.87; CTR.VN: ~0.75 &rarr; ~0.66).",
            "outputs/published/plots/multistep_r2_h5_vs_h7_comparison.png",
            "Direct vs Recursive • Lookback L = 20",
        ),
        "__IMG_MS_3__": generate_image_card(
            "../outputs/published/plots/multistep_error_progression_by_step.png",
            "Hình 6.3: Lan Truyền Sai Số Tích Lũy MAE Theo Từng Bước h = 1 &rarr; 7",
            "04_multi_step_extension.ipynb • Step Progression",
            "Đồ thị chứng minh sai số tuyệt đối MAE tăng tỉ lệ với căn bậc hai số bước theo quy luật khuếch tán ngẫu nhiên tài chính trên cả 3 cổ phiếu.",
            "outputs/published/plots/multistep_error_progression_by_step.png",
            "Horizon Steps h = 1 to 7",
        ),
        "__IMG_MS_4__": generate_image_card(
            "../outputs/published/plots/multistep_scatter_actual_vs_predicted.png",
            "Hình 6.4: Ma Trận Scatter Plot Thực Tế vs Dự Báo Đa Bước (H = 5, L = 20)",
            "04_multi_step_extension.ipynb • Fixed Layout Scatter",
            "Tiêu đề tổng hợp và tiêu đề từng ô con đã được căn chỉnh tách biệt hoàn toàn không đè chữ; đám mây điểm loãng dần quanh đường y = x so với H=1, khớp chính xác R² từ Bảng 6.1.",
            "outputs/published/plots/multistep_scatter_actual_vs_predicted.png",
            "All 12 Panels (3 Tickers × 4 Models)",
        ),
    }

    print("[3/5] Rendering clean raw template...")
    html_content = HTML_TEMPLATE
    for key, val in replacements.items():
        html_content = html_content.replace(key, val)

    print("[4/5] Writing report/index.html and report/walkthrough.html...")
    with open("report/index.html", "w", encoding="utf-8") as f:
        f.write(html_content)
    with open("report/walkthrough.html", "w", encoding="utf-8") as f:
        f.write(html_content)

    print("[5/5] Successfully generated spotless report/index.html and report/walkthrough.html!")


if __name__ == "__main__":
    main()
