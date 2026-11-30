# Báo cáo tổng kết

`report.pdf` là báo cáo kỹ thuật hoàn chỉnh cho dự án dự báo CTR.VN. Nội dung đi theo quy trình của `walkthrough.md` và `report/index.html`: dữ liệu và split theo thời gian → EDA → feature engineering → thiết kế mô hình → chọn cấu hình trên Validation → Holdout và walk-forward → dự báo đa bước → benchmark và ứng dụng.

Báo cáo tham chiếu 38 biểu đồ PNG đã xuất bản, đặt tại giai đoạn tương ứng trong phần nội dung; các bảng số liệu chi tiết được để ở phụ lục. Kết quả được tổng hợp từ artifact hiện có, không huấn luyện lại mô hình.

## Tệp trong thư mục

- `report.pdf`: bản PDF.
- `report.tex`: nguồn LaTeX đã biên dịch.
- `generate_report.py`: nội dung và bố cục báo cáo chính.
- `workflow_figures.tex`: các biểu đồ theo luồng thực nghiệm và phần diễn giải cạnh từng hình.
- `appendices.tex`: bảng số liệu mở rộng và danh mục artifact nguồn.
- `compile_report.py`: tạo `report.tex` và biên dịch bằng XeLaTeX.
- `figures/uth_logo.png`: logo trang bìa.

Các hình được tham chiếu trực tiếp từ `outputs/published/plots/` và `outputs/published/eda/`, không tạo bản sao.

## Biên dịch lại

Đứng tại thư mục dự án và chạy:

```text
python report/final_submission/compile_report.py --clean
```

Cần XeLaTeX và các font Computer Modern mà mẫu sử dụng.