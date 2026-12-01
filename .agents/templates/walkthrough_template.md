# Báo cáo Dự án — Dự báo Giá Cổ phiếu CTR.VN (`walkthrough.md`)

Nguồn báo cáo duy nhất của dự án (đặt tại `walkthrough.md` ở thư mục gốc). Viết bằng văn phong học thuật, dùng số liệu và ảnh thực từ artifacts đã chọn. Tiết chế in đậm (`**...**` / `\textbf{}`), in nghiêng (`\textit{}`) và caption: chỉ tô đậm các chỉ số, con số kết quả quan trọng và ý trọng tâm (tránh tô đậm dàn trải tên mô hình hoặc thuật ngữ lặp lại trong văn xuôi); `\textit{...}` chỉ dùng cho trích dẫn, tài liệu tham khảo hoặc chú thích (không in nghiêng đại trà thuật ngữ phổ thông); caption dùng `labelfont=bf, textfont=normalfont` (chỉ in đậm nhãn `Figure`/`Table`). Không thêm dòng phiên bản/ngày biên tập nếu không có yêu cầu. Nhật ký sửa code, lỗi môi trường và console log giữ local, ngoài báo cáo.

## 1. Bài toán và thiết kế tổng thể

### 1.0. Đề bài và phạm vi đã thống nhất
Tóm tắt đề gốc và yêu cầu mở rộng từ description, mục tiêu, ràng buộc, giả định chưa kiểm chứng. Chuyển thảo luận thành lý do phương pháp, không chép hội thoại.

### 1.1. Dữ liệu và hợp đồng tensor
Nguồn dataset, nhãn, kích thước, dtype, đầu vào/đầu ra; train/validation/test, seed, cách chống leakage.

### 1.2. Pipeline Execution Roadmap
Ánh xạ từng giai đoạn tới module/hàm có thật và artifact thực. Phân biệt notebook gọi backend gộp với cell tự thực hiện từng giai đoạn.

### 1.3. Thiết kế so sánh
Baseline và các cấu hình, câu hỏi thực nghiệm, biến được kiểm soát, metric chính và tiêu chí lựa chọn bằng validation.

## 2. Phương pháp và thiết kế thí nghiệm

### 2.1. EDA
Tính toàn vẹn, phân bố nhãn, mẫu đại diện, đặc điểm dữ liệu theo modality. Mỗi hình có diễn giải thực tế và ý nghĩa cho xử lý dữ liệu.

### 2.2. Preprocessing
Các phép biến đổi theo đúng thứ tự, scaler/statistics chỉ fit trên train; cách áp dụng cho validation/test; augmentation nếu thực sự dùng.

### 2.3. Feature engineering
Định nghĩa/công thức, lý do chọn, ví dụ tính và kiểm chứng toàn bộ dữ liệu; phân bố, tương quan và giới hạn. Ghi rõ đặc trưng nào thực sự đi vào model.

### 2.4. Mô hình
Kiến trúc, số tầng ẩn, kích thước tensor và cách tính số tham số cho từng cấu hình.

### 2.5. Huấn luyện và tìm siêu tham số
Loss, optimizer, momentum, scheduler và thời điểm step; epochs, batch, sanity test, seed, search space, sampler/pruner, ngân sách và checkpoint selection. Không chọn cấu hình bằng test.

### 2.6. Môi trường và tái lập
Local CPU/GPU hoặc Kaggle theo cấu hình; phiên bản thực từ snapshot của run, khác biệt và giới hạn kiểm chứng. Không suy diễn đã chạy Kaggle nếu chỉ chạy local.

## 3. Kết quả, thảo luận và kết luận

### 3.1. So sánh mô hình
Một bảng kết quả chính cho `CTR.VN` (đơn vị `VND` cho RMSE/MAE): đối chiếu 4 mô hình (`Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`) trên các horizon $H \in \{1, 5, 7\}$ và 2 nhánh đánh giá chéo (`main` Expanding Window CV, `rolling` Fixed Rolling Window CV) với đầy đủ 5 metrics (`RMSE`, `MAE`, `MAPE (%)`, $R^2$ Score, `Directional Accuracy (%)`), số tham số và thời gian huấn luyện khi đo được.

### 3.2. Hội tụ
Train/validation loss (`MSELoss` / `HuberLoss`); giải thích khoảng cách, epoch tốt nhất (Early Stopping) và dấu hiệu overfitting từ hình và history thực.

### 3.3. Trực quan hóa dự báo đa bước & Phân tích phần dư
Phân tích 3 nhóm biểu đồ bắt buộc: Actual vs Predicted Multi-step curves ($H = 1, 5, 7$), Residual Error Distribution (kiểm tra tính đối xứng và sai số cực đoan quanh biên độ $\pm 7\%$ sàn HOSE), và Performance Heatmap $R^2$ theo Fold và chiến lược `TH1: Cold Start` / `TH2: Warm Start`.

### 3.4. So sánh Cold Start (TH1) và Warm Start (TH2)
Đánh giá định lượng sự khác biệt giữa khởi tạo lại trọng số mỗi Fold (`TH1`) và kế thừa trọng số liên tục (`TH2`) trên cả nhánh `main` và `rolling`, phân tích hiện tượng thích nghi hay quên lãng khi thị trường đổi chế độ biến động.

### 3.5. So sánh optimizer và tuning
Fixed LR so với search (nếu chạy); best parameters, trạng thái trial, tiến trình và đường cong các optimizer. Giải thích tuned có thể kém baseline và các giới hạn ngân sách.

### 3.6. Save/load và kiểm chứng test
Kiến trúc, định dạng checkpoint (`.pt`), full test sau load (`app.py` / inference script), sai số so sánh trước/sau load. Nêu có/không lưu optimizer/scheduler state nếu bàn về resume.

### 3.7. Kết luận và giới hạn
Kết quả trả lời từng câu hỏi thực nghiệm, giới hạn khẳng định nhân quả và hướng thí nghiệm tiếp. Không đưa log gỡ lỗi phần mềm.

### 3.8. Nguồn và provenance
Tài liệu chính thức và nguồn dataset (`CTR.VN` - HOSE); dẫn ảnh/bảng trong `outputs/published/`, truy run gốc qua provenance (`outputs/runs/<run_id>/`). Nội dung chưa có bằng chứng phải ghi rõ, không điền số giả.

## Quy tắc biên tập PDF

- Biên tập đầy đủ phương pháp và phân tích kết quả; không biến PDF thành danh sách file, log hay code dump.
- Giữ bảng kết quả đầy đủ ở Section 3; Section 2 giải thích và dẫn chiếu để tránh lặp.
- Render để kiểm tra số trang, chữ, ảnh, caption (`labelfont=bf, textfont=normalfont`) và bảng, không khẳng định từ số dòng Markdown.
- Không tạo `REPORT.md` hoặc bản sao `walkthrough.md` trong `outputs/`. `README.md` chỉ hướng dẫn sử dụng.
