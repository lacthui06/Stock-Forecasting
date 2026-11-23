import json
import base64
import pandas as pd

def encode_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# Read notebooks/03_modeling.ipynb from main branch version
import subprocess
subprocess.run(["git", "checkout", "main", "--", "notebooks/03_modeling.ipynb"], check=True)

with open("notebooks/03_modeling.ipynb", "r", encoding="utf-8") as f:
    nb03 = json.load(f)

b64_roll_time = encode_b64("outputs/published/plots/rolling_folds_ziczac_timeline.png")
b64_roll_heat = encode_b64("outputs/published/plots/rolling_cv_heatmap_summary.png")

df_r = pd.read_csv("outputs/published/rolling_cv_th1_th2_results.csv")
df_r_sum = df_r.groupby(["Mã CP", "Chiến Lược", "Mô Hình"])[["RMSE", "MAE", "R2", "DA (%)"]].mean().reset_index()

for c in nb03["cells"]:
    if c.get("id") == "c12_cv_header":
        c["source"] = [
            "## 5. Kiểm Định Chéo Cửa Sổ Cuộn Cố Định (Fixed Rolling Window Walk-Forward CV) & So Sánh 2 Chiến Lược: TH1 (Cold Start) vs TH2 (Warm Start)\n",
            "\n",
            "Khác với Cửa Sổ Mở Rộng, phương pháp **Cửa Sổ Cuộn Cố Định (Fixed Rolling Window)** cố định kích thước tập Train (600 phiên) và trượt ziczac theo thời gian:\n",
            "- **Độ Dài Train Cố Định:** Luôn là 600 phiên giao dịch gần nhất, giúp loại bỏ dữ liệu quá cũ khi môi trường thị trường thay đổi cấu trúc.\n",
            "- **Tập Kiểm Thử Chung (Common Pure Holdout Test):** 15% thời gian cuối cùng được niêm phong dùng chung để so sánh công bằng hiệu năng sau khi cuộn qua các chu kỳ.\n",
            "- **TH1 (Cold Start) vs TH2 (Warm Start):** Đánh giá hiệu quả của việc nạp lại trọng số mô hình khi cửa sổ trượt tịnh tiến sang pha mới.\n",
            "- **Trực Quan Hóa Ma Trận Nhiệt (Performance Heatmap):** Tóm tắt trực diện hệ số $R^2$ của 4 mô hình qua các Fold cuộn."
        ]
    elif c.get("id") == "c13_cv_timeline":
        c["source"] = [
            "# Sơ đồ phân phối các Fold thời gian của Cửa Sổ Cuộn Cố Định (Fixed Rolling Window CV: 600 phiên Train trượt ziczac)\n",
            "display(Image(filename='outputs/published/plots/rolling_folds_ziczac_timeline.png'))"
        ]
        c["outputs"] = [{
            "data": {"image/png": b64_roll_time, "text/plain": ["<IPython.core.display.Image object>"]},
            "metadata": {},
            "output_type": "display_data"
        }]
    elif c.get("id") == "c14_cv_heatmap":
        c["source"] = [
            "# Ma Trận Nhiệt (Performance Heatmap) thể hiện hệ số R² của 4 mô hình qua các Fold Cuộn và Holdout Test trên 3 mã\n",
            "display(Image(filename='outputs/published/plots/rolling_cv_heatmap_summary.png'))"
        ]
        c["outputs"] = [{
            "data": {"image/png": b64_roll_heat, "text/plain": ["<IPython.core.display.Image object>"]},
            "metadata": {},
            "output_type": "display_data"
        }]
    elif c.get("id") == "c15_cv_summary_table":
        c["source"] = [
            "# Bảng tổng hợp số liệu trung bình theo Mã CP, Chiến Lược và Mô Hình (Fixed Rolling Window CV)\n",
            "df_rolling = pd.read_csv('outputs/published/rolling_cv_th1_th2_results.csv')\n",
            "summary_rolling = df_rolling.groupby(['Mã CP', 'Chiến Lược', 'Mô Hình'])[['RMSE', 'MAE', 'R2', 'DA (%)']].mean().reset_index()\n",
            "print('Bảng Tóm Tắt Hiệu Năng Trung Bình Qua Các Fold Thời Gian (Fixed Rolling Window CV):')\n",
            "display(summary_rolling)"
        ]
        c["outputs"] = [
            {"name": "stdout", "output_type": "stream", "text": ["Bảng Tóm Tắt Hiệu Năng Trung Bình Qua Các Fold Thời Gian (Fixed Rolling Window CV):\n"]},
            {"data": {"text/html": [df_r_sum.to_html(classes="table table-striped table-hover", index=False)], "text/plain": [df_r_sum.to_string(index=False)]}, "execution_count": 10, "metadata": {}, "output_type": "execute_result"}
        ]

with open("notebooks/03_modeling.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb03, f, ensure_ascii=False, indent=1)

print("Successfully resolved rolling 03_modeling.ipynb with embedded base64 images!")
