# Checklist — Trước khi nộp bài (Submission Gate)

Danh sách kiểm tra bắt buộc trước khi nộp lab. Mục đích là đảm bảo tài liệu sống đầy đủ, số liệu khớp log, và không còn nội dung chưa xác thực.

---

## 1. Tài liệu sống (Living Document Completeness)
- [ ] `walkthrough.md` ở thư mục gốc có đủ 3 Section: Bài toán, Phương pháp/thiết kế thí nghiệm, Kết quả.
- [ ] Section 1 mô tả đầy đủ bản tóm tắt cách hiểu đề bài (Mục 1.0), problem formulation, data contract, baseline, metric, ngưỡng chấp nhận.
- [ ] Section 2 giải thích EDA, preprocessing, feature engineering và thiết kế thí nghiệm; bảng kết quả đầy đủ đặt ở Section 3, không chép lặp.
- [ ] Section 3 có ma trận đánh giá định lượng, phân tích phần dư (Residual Error Distribution), phân tích lỗi theo horizon ($H \in \{1, 5, 7\}$) và nhánh CV (`main`/`rolling`, TH1/TH2), truy vết quyết định về Mục 1.0, kết luận.
- [ ] Không tồn tại file `SPEC.md` hay `REPORT.md` riêng lẻ.

## 2. Tính chính xác của số liệu (Numerical Accuracy)
- [ ] Mọi con số trong tài liệu khớp 100% với artifact thực nghiệm đã chọn và bảng metrics thực tế của dự án (`CTR.VN`).
- [ ] Không còn chỗ trống placeholder hoặc giá trị chưa điền.
- [ ] Các metric được ghi rõ đơn vị (`VND`, `%`) và số chữ số thập phân nhất quán.
- [ ] Không có tuyên bố định lượng nào thiếu bằng chứng từ artifact.
- [ ] Với bài toán hồi quy chuỗi thời gian (`CTR.VN`), đã ghi đủ bộ metric: `RMSE`, `MAE`, `MAPE (%)`, $R^2$ Score, và `Directional Accuracy (%)` trên từng mô hình (`Linear Regression`, `ARIMA(5,1,0)`, `LSTM`, `1D-CNN`).

## 3. Artifact và hình ảnh (Artifacts)
- [ ] Tất cả hình trực quan được nhúng hoặc tham chiếu đúng đường dẫn trong `outputs/published/` và có sẵn sau clone.
- [ ] Đầy đủ 3 nhóm biểu đồ bắt buộc: Actual vs Predicted Multi-step curves, Residual Error Distribution, và Performance Heatmap $R^2$ theo Fold và TH1/TH2 (cùng đường cong huấn luyện `train/val loss`).
- [ ] Mỗi hình đã được mở và diễn giải nội dung thực tế (độ lệch theo bước dự báo, phân bố phần dư, sự khác biệt giữa TH1 Cold Start và TH2 Warm Start), không chỉ liệt kê đường dẫn.
- [ ] Checkpoint tốt nhất đã được xác thực save/load và ghi rõ đường dẫn.

## 4. Kiểm toán chất lượng (Quality Audit)
- [ ] Đã kiểm tra leakage/split/fit-on-train; tăng mức kiểm toán theo dataset/baseline khi đáng ngờ. Ghi rõ kiểm tra chưa chạy, không bắt buộc permutation test cho mọi bài.
- [ ] Không có emoji, icon, hay ký tự phi chuẩn trong bất kỳ file nào.
- [ ] Tiết chế in đậm, in nghiêng & caption trong báo cáo/PDF: chỉ tô đậm chỉ số, con số nổi bật và ý trọng tâm (không tô đậm tràn lan tên mô hình hoặc thuật ngữ thông thường); `\textit{...}` chỉ dùng cho trích dẫn/tài liệu tham khảo/chú thích (không in nghiêng đại trà thuật ngữ phổ thông); caption dùng `labelfont=bf, textfont=normalfont` (chỉ in đậm nhãn Figure/Table).
- [ ] Code trong `src/` đã được refactor sạch, không còn biến toàn cục hay hằng số hard-code.
- [ ] Notebook đã chạy có đầy đủ output đã được đưa lên Git.

## 5. Tái lập (Reproducibility)
- [ ] Có hướng dẫn một lệnh để tái lập kết quả từ checkpoint tốt nhất.
- [ ] Hướng dẫn cài đặt môi trường đầy đủ.
- [ ] Phiên bản thư viện chính và phiên bản trình thông dịch Python đã được ghi lại.
- [ ] Yêu cầu Python thật (`Requires-Python` suy ra từ các pin) đã được ghi, không chỉ phiên bản đã chạy.
- [ ] Mỗi run được dùng có `outputs/runs/<run_id>/environment_snapshot.json`, bản publish đã khử thông tin riêng tư; giải thích khác biệt giữa phiên bản đã chạy và constraint requirements.

- [ ] Không có nhật ký sửa code/lỗi môi trường hay console log thô trong báo cáo hoặc bộ publish; nhận xét phân tích sai số vẫn được giữ.
- [ ] PDF khi được yêu cầu đã render kiểm tra số trang, caption, bảng và ảnh; không suy ra từ độ dài Markdown.
- [ ] Clone đủ để đọc báo cáo; hướng dẫn full artifacts để thực thi nói đúng khả năng hiện có và không có link Release giả.

## 6. Xác nhận cuối
- [ ] Repository đã push lên remote và trạng thái làm việc sạch.
- [ ] Đã xác nhận link notebook Kaggle (nếu có) hoạt động và hiển thị đúng output.
- [ ] Đã đọc lại toàn bộ walkthrough một lượt như người chấm sẽ đọc.
