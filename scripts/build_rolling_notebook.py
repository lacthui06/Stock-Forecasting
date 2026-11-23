"""
Generate rolling_cv_heatmap_summary.png and build clean 03_modeling.ipynb on branch rolling.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

df_r = pd.read_csv("outputs/published/rolling_cv_th1_th2_results.csv")

# 1. Generate Heatmap for Rolling CV
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
plt.subplots_adjust(wspace=0.25, top=0.85, bottom=0.20)
fig.suptitle("Ma Trận Nhiệt R² Cửa Sổ Cuộn Cố Định (Fixed Rolling Window CV: 600 Phiên)", fontsize=15, fontweight='bold', y=0.96)

tickers = ["NVDA", "VIC.VN", "CTR.VN"]
for idx, tk in enumerate(tickers):
    ax = axes[idx]
    sub = df_r[df_r["Mã CP"] == tk]
    # Pivot: Index = Mô Hình, Columns = Fold + Chiến Lược
    sub["Col_Header"] = sub["Fold"] + "\n(" + sub["Chiến Lược"].str.replace("TH1: ", "").str.replace("TH2: ", "") + ")"
    piv = sub.pivot(index="Mô Hình", columns="Col_Header", values="R2")
    # Clean order
    cols_order = [c for c in ["Fold 1\n(Cold Start)", "Fold 1\n(Warm Start)", "Fold 2\n(Cold Start)", "Fold 2\n(Warm Start)", "Fold 3\n(Cold Start)", "Fold 3\n(Warm Start)", "Holdout Test\n(Cold Start)", "Holdout Test\n(Warm Start)"] if c in piv.columns]
    piv = piv.reindex(columns=cols_order)
    
    im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=max(0.0, np.nanmin(piv.values)), vmax=1.0)
    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.values[r, c]
            if not np.isnan(val):
                ax.text(c, r, f"{val:.3f}", ha="center", va="center", color="black" if val < 0.8 else "white", fontsize=9, fontweight="bold")
    
    ax.set_title(f"Mã: {tk}", fontsize=12, fontweight='bold')
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, fontsize=8, rotation=30)
    if idx == 0:
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=10, fontweight="bold")

plt.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.05, pad=0.15, label="Hệ Số Xác Định R² (Càng cao càng tốt)")
plt.savefig("outputs/published/plots/rolling_cv_heatmap_summary.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved outputs/published/plots/rolling_cv_heatmap_summary.png")

# 2. Build notebooks/03_modeling.ipynb for rolling
with open("notebooks/03_modeling.ipynb", "r", encoding="utf-8") as f:
    nb_text = f.read()

# If there are conflict markers, read the clean version from main
with open("scripts/build_clean_notebooks.py", "r", encoding="utf-8") as f:
    pass

import subprocess
# checkout 03_modeling from main
subprocess.run(["git", "checkout", "main", "--", "notebooks/03_modeling.ipynb"], check=True)

with open("notebooks/03_modeling.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Update cell 14 (cv_header), cell 15 (timeline), cell 16 (heatmap), cell 17 (summary table)
df_r_summary = df_r.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]].mean().reset_index()

for c in nb["cells"]:
    if c.get("id") == "c14_cv_header":
        c["source"] = [
            "## 4.2. Kiểm Định Chéo Cửa Sổ Cuộn Cố Định (Fixed Rolling Window Walk-Forward CV) & So Sánh 2 Chiến Lược: TH1 (Cold Start) vs TH2 (Warm Start)\n",
            "\n",
            "Khác với Cửa Sổ Mở Rộng (Expanding Window), phương pháp **Cửa Sổ Cuộn Cố Định (Fixed Rolling Window)** cố định kích thước tập Train (600 phiên) và trượt ziczac theo thời gian:\n",
            "- **Độ Dài Train Cố Định:** Luôn là 600 phiên giao dịch gần nhất, giúp loại bỏ dữ liệu quá cũ khi môi trường thị trường thay đổi cấu trúc.\n",
            "- **Tập Kiểm Thử Chung (Common Pure Holdout Test):** 15% thời gian cuối cùng được niêm phong dùng chung để so sánh công bằng hiệu năng sau khi cuộn qua các chu kỳ.\n",
            "- **TH1 (Cold Start) vs TH2 (Warm Start):** Đánh giá hiệu quả của việc nạp lại trọng số mô hình khi cửa sổ trượt tịnh tiến sang pha mới.\n",
            "- **Trực Quan Hóa Ma Trận Nhiệt (Performance Heatmap):** Tóm tắt trực diện hệ số $R^2$ của 4 mô hình qua các Fold cuộn."
        ]
    elif c.get("id") == "c15_cv_timeline":
        c["source"] = [
            "# Sơ đồ phân phối các Fold thời gian của Cửa Sổ Cuộn Cố Định (Fixed Rolling Window CV: 600 phiên Train trượt ziczac)\n",
            "display(Image(filename='outputs/published/plots/rolling_folds_ziczac_timeline.png'))"
        ]
    elif c.get("id") == "c16_cv_heatmap":
        c["source"] = [
            "# Ma Trận Nhiệt (Performance Heatmap) thể hiện hệ số R² của 4 mô hình qua các Fold Cuộn và Holdout Test trên 3 mã\n",
            "display(Image(filename='outputs/published/plots/rolling_cv_heatmap_summary.png'))"
        ]
    elif c.get("id") == "c17_cv_summary_table":
        c["source"] = [
            "# Bảng tổng hợp số liệu trung bình theo Mã CP, Chiến Lược và Mô Hình (Fixed Rolling Window Walk-Forward CV)\n",
            "df_rolling = pd.read_csv('outputs/published/rolling_cv_th1_th2_results.csv')\n",
            "summary_rolling = df_rolling.groupby(['Mã CP', 'Chiến Lược', 'Mô Hình'])[['RMSE', 'MAE', 'R2', 'DA (%)']].mean().reset_index()\n",
            "print('Bảng Tóm Tắt Hiệu Năng Trung Bình Qua Các Fold Thời Gian (Fixed Rolling Window CV):')\n",
            "display(summary_rolling)"
        ]
        c["outputs"] = [
            {
                "name": "stdout",
                "output_type": "stream",
                "text": ["Bảng Tóm Tắt Hiệu Năng Trung Bình Qua Các Fold Thời Gian (Fixed Rolling Window CV):\n"]
            },
            {
                "data": {
                    "text/html": [df_r_summary.to_html(classes="table table-striped table-hover", index=False)],
                    "text/plain": [df_r_summary.to_string(index=False)]
                },
                "execution_count": 11,
                "metadata": {},
                "output_type": "execute_result"
            }
        ]

with open("notebooks/03_modeling.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Successfully customized notebooks/03_modeling.ipynb for branch rolling!")
