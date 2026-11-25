# **Mẫu đăng ký đề tài**
1. Tên đề tài: Nghiên cứu và Xây dựng Hệ thống Học sâu Dự đoán Giá Cổ phiếu Đa bước (Multi-step Stock Price Forecasting) với LSTM và 1D-CNN: Thực nghiệm trên Cổ phiếu Viettel Construction (`CTR.VN`).
2. Hướng chính: AI dự đoán chuỗi thời gian tài chính (Financial Time-series Forecasting).
3. Người sử dụng và vấn đề:
   - **Người sử dụng**: Nhà đầu tư cá nhân, chuyên viên phân tích kỹ thuật và định lượng (Quant Analyst) trên thị trường chứng khoán Việt Nam.
   - **Vấn đề khó khăn**: Cổ phiếu hạ tầng viễn thông `CTR.VN` (Sàn HOSE, biên độ trần/sàn $\pm 7\%$) trải qua các pha chuyển chế độ xu hướng rõ rệt (tăng trưởng chu kỳ 2022–2024 và điều chỉnh giảm 2025–2026); các mô hình hồi quy tuyến tính hoặc thống kê ARIMA gặp hạn chế khi mở rộng chân trời dự báo đa bước hoặc dịch chuyển xu hướng; cần một giao diện trực quan hóa thực nghiệm giúp đối chiếu trực tiếp nhiều mô hình và chân trời dự báo.
4. Mục tiêu: Dự đoán giá đóng cửa (`Close`, đơn vị VND) của cổ phiếu `CTR.VN` tại cả ba chân trời $H = 1$ (đơn bước), $H = 5$ (1 tuần giao dịch) và $H = 7$ (7 phiên kế tiếp) từ cửa sổ quan sát cố định $L = 5$ ngày giao dịch (1 tuần giao dịch trọn vẹn), đi kèm giao diện tương tác Streamlit (`app.py`).
5. Dữ liệu:
   - **Nguồn**: [Yahoo Finance via `yfinance`](https://pypi.org/project/yfinance/).
   - **Mã cổ phiếu duy nhất**: `CTR.VN` (Tổng Công ty CP Công trình Viettel - Sàn HOSE, Việt Nam).
   - **Trường dữ liệu**: `Open`, `High`, `Low`, `Close`, `Volume`, `Dividends`, `Stock Splits` (nến ngày `1d`, đơn vị VND).
   - **Quy mô thực tế**: 1,238 phiên giao dịch lịch sử (`2022-02-23` $\to$ `2026-11-20`), phân chia 70% Train (866) / 15% Validation (185) / 15% Holdout Test (187).
   - **Bộ đặc trưng rút gọn**: 4 đặc trưng định lượng trực giao dừng $I(0)$ (`log_return`, `intraday_spread`, `volume_ratio`, `trend_dist_ma20`).
   - **Quyền sử dụng & Dự phòng**: Dữ liệu công khai, lưu snapshot CSV bất biến tại `data/raw/CTR.VN.csv` để tái lập offline và dự phòng giới hạn API.
6. Phạm vi:
   - Bài toán hồi quy chuỗi thời gian đơn bước ($H = 1$) và đa bước ($H = 5, 7$).
   - Cửa sổ nhìn lại cố định: $L = 5$ ngày giao dịch (1 tuần giao dịch).
   - 4 mô hình đối đầu duy nhất: **Linear Regression**, **ARIMA(5,1,0)**, **LSTM**, **1D-CNN**.
   - 2 chiến lược kiểm chứng thời gian trên 2 nhánh Git: `main` (Expanding Window Walk-Forward CV) và `rolling` (Fixed Rolling Window Walk-Forward CV: 600 phiên), mỗi nhánh kiểm thử đủ **TH1 (Cold Start)** và **TH2 (Warm Start)**.
7. Phương pháp:
   - Chia tập theo trục thời gian tuyến tính (chronological split, no shuffle), fit `MinMaxScaler` / tham số thống kê chỉ trên tập Train.
   - Trích xuất 4 đặc trưng định lượng trực giao dừng $I(0)$ và chuyển không gian mục tiêu sang Log Return dừng $I(0)$ cho LSTM / 1D-CNN, sau đó khôi phục giá VND theo công thức nhân quả $\hat{P}_{t+h} = P_t \exp(\hat{r}_{t+h})$.
   - Đánh giá trên cùng Holdout Test độc lập và Walk-Forward CV qua 4 lớp mô hình.
8. Sản phẩm:
   - Mã nguồn module hóa trong `src/` theo kiến trúc Clean Architecture kèm bộ kiểm thử tự động `pytest`.
   - Bộ 4 Jupyter Notebooks chuyên biệt (`01_eda.ipynb`, `02_feature_engineering.ipynb`, `03_modeling.ipynb`, `04_multi_step_extension.ipynb`).
   - Trọng số mô hình đã huấn luyện thực tế tại `outputs/published/models/`.
   - Ứng dụng web tương tác **Streamlit (`app.py`)** phục vụ Backtest Holdout Test và Live Forecast 5 phiên gần nhất.
   - Báo cáo kỹ thuật tổng hợp HTML (`report/index.html`, `report/walkthrough.html`) và tài liệu sống (`walkthrough.md`).
9. Đánh giá:
   - **Chỉ số định lượng**: RMSE (VND), MAE (VND), MAPE (%), $R^2$ Score.
   - **Chỉ số xu hướng**: Directional Accuracy — DA (%).
   - **Kịch bản**: Chronological 70/15/15 Split ($H \in \{1, 5, 7\}$), Expanding Window CV (`main`), Fixed Rolling Window CV (`rolling`) với TH1/TH2.
10. Kế hoạch và rủi ro:
    - **Phân công & Timeline**: Thực hiện theo quy trình dữ liệu $\to$ đặc trưng $\to$ huấn luyện đối đầu $\to$ kiểm chứng CV & đóng gói giao diện Streamlit $\to$ nghiệm thu.
    - **Rủi ro**: Lỗi mạng API `yfinance` $\to$ xử lý bằng snapshot cache CSV `data/raw/CTR.VN.csv`; biến động regime shift $\to$ phân tích trực tiếp qua so sánh Expanding vs Rolling Window và TH1 Cold vs TH2 Warm Start.

# **Báo cáo nên có**
- Báo cáo vấn đề và phạm vi (`CTR.VN`, `L=5`, `H=1,5,7`, 4 đặc trưng rút gọn);
- dữ liệu mẫu và mô tả (1,238 phiên `CTR.VN`, phân tích EDA & kiểm định ADF/KPSS);
- mã nguồn module hóa (`src/`), 4 notebooks, script tái lập và kiểm thử tự động;
- hướng dẫn cài đặt/chạy CLI & ứng dụng Streamlit (`app.py`);
- demo trực quan Backtest & Live Forecast trên Streamlit;
- kết quả so sánh đầy đủ 4 mô hình qua 3 Case Split và TH1/TH2;
- phân tích lỗi, suy giảm $R^2$ theo chân trời và giới hạn mô hình.

# **Thời gian | Công việc | Kết quả cần có**

Tuần 1 | Khảo sát nghiệp vụ, chốt phạm vi `CTR.VN` ($L=5$), chuẩn bị dữ liệu và bộ 4 đặc trưng rút gọn, xây dựng baseline Linear & ARIMA | Phiếu đăng ký, tài liệu đặc tả, EDA trên Train, baseline làm mốc so sánh

Tuần 2 | Tích hợp LSTM & 1D-CNN trên không gian Log Return $I(0)$, kiểm định Expanding CV (`main`) & Rolling CV (`rolling`) với TH1/TH2 | Checkpoints thực tế, bảng kết quả H=1 và H=5/7, phân tích lỗi

Tuần 3 | Phát triển giao diện Streamlit (`app.py`), hoàn thiện 4 notebooks, báo cáo HTML và kiểm thử toàn hệ thống | Web UI Streamlit chạy trực tiếp, 4 notebooks, báo cáo HTML, mã nguồn & hướng dẫn chạy
