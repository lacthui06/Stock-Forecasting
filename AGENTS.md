# Project Agent Rules & Development Standards

Dự án này tuân theo quy chuẩn kỹ thuật phần mềm và nghiên cứu thực nghiệm nghiêm ngặt được định nghĩa trong `.agents/`.

## 1. Nguyên tắc cốt lõi (Core Principles)
- **Spec First**: Mọi thay đổi logic hay mô hình đều phải cập nhật và phản ánh trong [walkthrough.md](./walkthrough.md) trước khi code.
- **Tài liệu sống duy nhất**: [walkthrough.md](./walkthrough.md) là tài liệu duy nhất theo dõi bài toán, phương pháp và kết quả thực nghiệm. Không tạo các file `SPEC.md` hay `REPORT.md` rời rạc.
- **Chống rò rỉ dữ liệu (No Data Leakage)**: Với dữ liệu chuỗi thời gian, phân chia tập Train / Val / Test TUYỆT ĐỐI theo trục thời gian (`time-based split`), không shuffle. Khởi tạo và fit `MinMaxScaler` chỉ trên tập Train.
- **Tính xác thực của số liệu (Numerical Accuracy)**: Không bịa đặt chỉ số hay dùng placeholder giả định. Mọi kết quả RMSE, MAE, MAPE, R2 phải được ghi nhận từ log chạy thực nghiệm (`outputs/runs/<run_id>/`).
- **Tiết chế in đậm, in nghiêng & caption (Restrained Formatting)**: Khi viết báo cáo (`walkthrough.md`, LaTeX/PDF), chỉ tô đậm các chỉ số, con số kết quả quan trọng và ý trọng tâm; không tô đậm tràn lan tên mô hình hoặc thuật ngữ lặp lại trong văn xuôi. Tiết chế in nghiêng: `\textit{...}` chỉ dùng cho trích dẫn, tài liệu tham khảo hoặc chú thích; không in nghiêng đại trà các thuật ngữ phổ thông. Định dạng caption dùng `labelfont=bf, textfont=normalfont` (chỉ in đậm nhãn `Figure`/`Table`, phần nội dung mô tả giữ chữ thường).

## 2. Checklists áp dụng
- Khởi tạo & Cấu trúc thư mục: Tuân thủ [.agents/checklists/new_lab_bootstrap.md](.agents/checklists/new_lab_bootstrap.md).
- Trước khi commit: Tuân thủ [.agents/checklists/pre_commit.md](.agents/checklists/pre_commit.md).
- Trước khi nghiệm thu: Tuân thủ [.agents/checklists/pre_submission.md](.agents/checklists/pre_submission.md) (quy đổi chỉ số sang bài toán Hồi quy).

## 3. Quy ước định dạng bài toán (Regression Context)
- **Target**: Giá đóng cửa (`Close`, đơn vị VND).
- **Mã cổ phiếu duy nhất**: `CTR.VN` (Tổng Công ty CP Công trình Viettel - Sàn HOSE, biên độ trần/sàn $\pm 7\%$).
- **Lookback Window**: Cố định $L = 5$ ngày giao dịch (1 tuần giao dịch trọn vẹn).
- **Bộ đặc trưng rút gọn**: 4 đặc trưng định lượng trực giao dừng $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`).
- **Forecast Horizons**: $H = 1$ (đơn bước, `03_modeling.ipynb`), $H = 5$ & $H = 7$ (đa bước, `04_multi_step_extension.ipynb`).
- **4 Mô hình đối đầu**: `Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`.
- **2 Nhánh đánh giá chéo**: `main` (Expanding Window CV) và `rolling` (Fixed Rolling Window CV), áp dụng `TH1: Cold Start` và `TH2: Warm Start`.
- **Giao diện tương tác (UI)**: Ứng dụng web Streamlit (`app.py`) tải checkpoint thực tế phục vụ Backtest và Live Forecast.
- **Metrics chuẩn**: RMSE, MAE, MAPE (%), $R^2$ Score, Directional Accuracy (%).
- **Visualizations bắt buộc**:
  - Actual vs Predicted Multi-step curves.
  - Residual Error Distribution.
  - Performance Heatmap $R^2$ theo Fold và TH1/TH2.

## 4. Tài liệu tham chiếu kỹ thuật (Technical References)
- Pipeline học sâu & chuỗi thời gian: [.agents/skills/time-series-dl-pipeline/SKILL.md](.agents/skills/time-series-dl-pipeline/SKILL.md).
- Quy trình EDA & kiểm định dừng: [docs/time_series.md](docs/time_series.md).
- Quy chuẩn vòng lặp huấn luyện PyTorch: [docs/dl_training.md](docs/dl_training.md) và [docs/dl_flow.md](docs/dl_flow.md).
- Tiền xử lý dữ liệu và Custom Dataset: [docs/dl_data.md](docs/dl_data.md).
