#Stock Forecasting For Deep Learning (LSTM & 1D-CNN)
## Dự báo giá cổ phiếu, thực nghiệm trên NVIDIA (NVDA).

**10-Minute Project Presentation — Content Specification**  
Cập nhật: 2026-11-13. Chỉ đặc tả nội dung Markdown; không cập nhật HTML trong lượt này.

## 1. Presentation Overview

- **Mục tiêu:** giải thích bài toán, dữ liệu, thiết kế học sâu, kiến trúc và cách kiểm chứng của chính dự án.
- **Đối tượng:** giảng viên và sinh viên học Deep Learning.
- **Ngôn ngữ:** tiếng Việt; giữ thuật ngữ kỹ thuật cần thiết. Tên tiếng Anh giữ đúng câu human chốt, gồm từ “For”.
- **Thời lượng:** ngân sách 600 giây = 10:00; Q&A ngoài thời lượng.
- **Core narrative:** FROM PROBLEM TO PREDICTION.
- **Mạch:** Problem → Data → Task Definition → Data Preparation → Deep Learning Model → System Implementation → Experimental Evidence → Conclusion. Thứ tự slide đặt formulation trước dataset overview theo timing prompt.
- **Phương pháp:** kết hợp chữ và visual thông tin + các Card UI, hay bảng hay cách thức nào đó hợp lí. bố cục hợp lí phải chia nằm gọn trong 1 trang
chia thành header, section và footer
- **Phạm vi chỉnh sửa được duyệt:** soạn lại file hiện tại `presentaition-HTML/presentation_10min.md`; không tạo bản thứ hai ở `report/presentation-HTML/`, không sửa tài liệu hoặc source khác.
- **Quy ước HTML tương lai:** chỉ On-slide Content là chữ chính trên slide; không dồn speaker script, source evidence và checklist lên màn hình.
- **Trạng thái nội dung:** yêu cầu đã chốt được tách khỏi hiện thực. Các stage ML mang nhãn **[PLANNED]** dù thiết kế đã xác nhận; **[IMPLEMENTED]** chỉ dùng cho artifact thực tồn tại và được kiểm tra. Thiếu evidence ghi **[NEEDS VERIFICATION: …]**.

## 2. Project Facts & Verification

### 2.1. Facts đã đối chiếu

| Nội dung | Quyết định / evidence | Trạng thái |
|---|---|---|
| Tên trình bày | Tên và tiêu đề phụ đầu tài liệu, theo human mới nhất | CONFIRMED; tên cũ trong tài liệu khác chưa đổi |
| Task | Hồi quy Close NVDA; single-step và multi-step | CONFIRMED |
| Dữ liệu | Yahoo Finance/yfinance, 5y mới nhất lấy được, 1d, USD, (auto_adjust=False : cần có giải thích ngắn về cái này này) | CONFIRMED |
| Feature/target | Lịch sử Close, F=1 → Close tương lai; raw (OHLCV cũng càn giải thihcs này) không tự thành features | CONFIRMED |
| IO | L=60, H=1/5; X=(B,60,1), CNN chuyển (B,1,60), Y=(B,H) | CONFIRMED|
| Split | 70/15/15 theo thời gian, khóa biên trước EDA; giữ biên sau cleaning | CONFIRMED |
| Mạng | LSTM 2 lớp, hidden64/dropout0.2 cơ sở; CNN C→C/2, kernel3, padding1 | Thiết kế xác nhận; [PLANNED] code |
| Multi-step | Recursive reuse H=1; Direct multi-output học H=5 | CONFIRMED / [PLANNED] |
| Baseline | LR dùng 60 Close; ARIMA A fit toàn train, (5,1,0), trend='n', append(refit=False) khi có actual mới | CONFIRMED / [PLANNED] |
| Tuning | Optuna, 4 study × 10 trial, tổng tối đa 40; không còn giới hạn 4 cấu hình/họ | CONFIRMED / [PLANNED] |
| Training | AdamW, MSE scaled, batch32, seed42, tối đa50 epoch/trial, patience10 | CONFIRMED / [PLANNED] |
| Evaluation | Rolling-origin, chung cohort đủ H5; không retrain bằng test; inverse scaling trước metric | CONFIRMED / [PLANNED] |
| Artifacts hiện có | Config, tài liệu; src/__init__.py, tests/__init__.py; README module | [IMPLEMENTED] khung, không phải ML pipeline |
| Kết quả | Không có run/checkpoint/dataset snapshot được thấy trong inventory; walkthrough để bảng trống | [NEEDS VERIFICATION: kết quả chưa có evidence] |

### 2.2. Chi tiết kỹ thuật cho người soạn slide

- **Search space:** learning rate 1e-4…1e-2 log; AdamW weight decay 1e-6…1e-3 log; LSTM hidden/CNN channels trong {32,64,128}. Cấu hình cơ sở hidden64/C64 nằm trong phạm vi, không gọi là tối ưu.
- **Sampler/pruner:** TPE seed42, startup3; MedianPruner startup5 trial hoàn thành, warmup10. Không hứa trial6 chắc chắn bị xét/cắt hoặc pruning sẽ tiết kiệm bao nhiêu.
- **Scheduler/gradient:** CosineAnnealingLR, T_max50, eta_min0; clip norm1.0 theo DESIGN. Chưa kiểm qua runtime.
- **Checkpoint:** chọn theo validation; test không được chọn checkpoint. Thiết kế dùng best checkpoint train-only chưa mở thêm bước refit train+val; chi tiết gate/schema là thiết kế cần triển khai.
- **Metrics:** MAE=mean(|e|), MSE=mean(e²), RMSE=sqrt(MSE), với e=actual−predicted. MAE/RMSE đơn vị USD; MSE giá gốc USD², loss MSE scaled phải ghi nhãn riêng.
- MAE/MSE/RMSE/MAPE báo từng h và gộp N×H cặp. RMSE gộp là căn của MSE gộp, không trung bình RMSE từng bước. R² gộp là trung bình đều R² theo bước; undefined không bỏ ngầm.
- MAPE actual=0 ghi undefined/lý do; không thêm epsilon hay bỏ mẫu ngầm. Gần0 phải nêu độ nhạy.
- DA so hướng dự báo và actual so với Close tại forecast origin, sign(0)=0; bước1 là chính, bước2…5 bổ sung. DA không đo lợi nhuận.
- Rolling-origin dùng actual mới khi thời gian tiến tới origin sau; trong một forecast H5, recursive không nhìn actual của năm bước chưa xuất hiện.
- Cùng snapshot/split/target/origins để so sánh; công bố ARIMA dùng lịch sử fit toàn train khác window60 của DL/LR. Không gọi mọi model có cùng độ dài lịch sử.
- Không thêm Naive, mô hình mới hoặc feature mới chỉ để khớp dàn ý chung.

### 2.3. Missing information và inconsistencies

| Vấn đề | Bằng chứng / cách xử lý trong bản trình bày |
|---|---|
| Tên cũ trong DEFINE và tokens | Human mới chốt tên mới; dùng tên mới ở file này. Không sửa các nguồn khác trong lượt này |
| Prompt đính kèm vẫn có STOCKVISION và đường dẫn mới | Chỉ dẫn trực tiếp và câu trả lời human ưu tiên: tên mới, cập nhật file hiện tại |
| README/5min/walkthrough roadmap dùng src/data và tên file cũ | Dùng phân lớp và src/datasets của DESIGN hiện hành; gọi rõ là thiết kế. Thư mục thực có README nhưng chưa có file thuật toán |
| DEFINE một số chỗ storage còn TBD trong khi DESIGN duyệt SQLite | Ghi lựa chọn thiết kế Optuna SQLite trong run, chưa claim có database/resume đã chạy; không tự sửa nguồn |
| Skills generic đặt EDA trước split, đơn vị VNĐ, Huber hoặc ngưỡng overfit về0 | Không áp dụng các phần trái yêu cầu đã chốt: split trước EDA, USD, MSE; ngưỡng sanity còn cần plan kiểm thử |
| Snapshot/data quality | [NEEDS VERIFICATION: range thực tế, số dòng, schema nguồn, missing/duplicate/outlier]; không suy ra 5 năm bằng một số phiên cố định |
| Cleaning/features | [NEEDS VERIFICATION: findings EDA và human policy]; không tự chọn fill, drop, IQR, Z-score hoặc thêm chỉ báo |
| Runtime | requirements chỉ lower bounds; thiếu Optuna. [NEEDS VERIFICATION: phiên bản tương thích, Kaggle GPU/runtime và thư viện lịch NASDAQ] |
| Chi tiết triển khai | [NEEDS VERIFICATION: rounding split, policy gap/window, tolerance save/load, ngưỡng sanity overfit, UI Notebook]; không biến proposed contract thành code |
| Experiments | Chưa có log, checkpoint, benchmark hoặc metrics; không kết luận thắng, nhanh hơn hay ý nghĩa thống kê |

## 3. Slide-by-Slide Content

### Slide 01 - Project Introduction

**Duration:** 00:20

**Main message:** Dự báo đa bước NVDA bằng học sâu, kiểm chứng bằng đối chứng.

**Objective:** Nhận diện đề tài và trạng thái nghiên cứu.

**On-slide Content:**

- Multi-Step Stock Price Forecasting For Deep Learning (LSTM & 1D-CNN)
- Dự báo giá cổ phiếu đa bước, thực nghiệm trên NVIDIA (NVDA).
- FROM PROBLEM TO PREDICTION

**Visual Direction:** Cover editorial, tiêu đề chia 3 dòng có chủ đích; tiêu đề phụ bên dưới, không dùng wordmark cũ.

**Diagram / Chart Specification:** Dải 60 phiên lịch sử → 5 phiên tương lai; chỉ ô biểu tượng, không đặt giá giả.

**Speaker Script:**

Kính chào thầy cô và các bạn. Đề tài của nhóm là dự báo giá cổ phiếu đa bước bằng LSTM và CNN một chiều, thực nghiệm trên NVIDIA. Trong mười phút, nhóm trình bày từ bài toán đến thiết kế kiểm chứng. Hiện dự án chưa có kết quả huấn luyện để kết luận mô hình nào tốt hơn.

**Source Evidence:** R1 DEFINE/01; R2 §2–3; R9 đổi tên theo human.

**Transition:** Trước hết, vì sao cần nghiên cứu dự báo nhiều phiên?

### Slide 02 - Problem Understanding

**Duration:** 00:55

**Main message:** Cần một phép so sánh dự báo có thể kiểm tra, thay vì mặc định học sâu tốt hơn.

**Objective:** Làm rõ WHAT, WHY, WHO và giới hạn sử dụng.

**On-slide Content:**

- WHAT: dự báo chuỗi Close của 5 phiên kế tiếp.
- WHY: người xem cần tham khảo diễn biến nhiều phiên và sai số.
- WHO: nhà đầu tư cá nhân, chuyên viên phân tích; bối cảnh học thuật.
- Câu hỏi: LSTM/1D-CNN có giảm MAE và RMSE so với LR/ARIMA?
- Ngoài phạm vi: tín hiệu mua bán, cam kết lợi nhuận, HTTP service.

**Visual Direction:** Một câu hỏi nghiên cứu nổi bật; hai cột nhu cầu và giới hạn.

**Diagram / Chart Specification:** Nhu cầu → câu hỏi thực nghiệm → bằng chứng cần thu; không đưa thống kê thị trường chưa kiểm chứng.

**Speaker Script:**

Vấn đề cụ thể là chuyển lịch sử giá thành một chuỗi dự báo ngắn hạn và kiểm tra sai số của chuỗi đó. Một con số cho ngày mai chưa cho thấy diễn biến của cả năm phiên tiếp theo. Người dùng định hướng là nhà đầu tư cá nhân và chuyên viên phân tích, nhưng bài này được thực hiện trong khuôn khổ nghiên cứu học phần. Giá cổ phiếu chịu ảnh hưởng của các sự kiện chưa xuất hiện trong lịch sử đầu vào. Vì vậy, nhóm không giả định mạng học sâu chắc chắn dự báo tốt. Câu hỏi là trên cùng dữ liệu kiểm thử, LSTM hoặc CNN có giảm MAE và RMSE so với Linear Regression và ARIMA hay không. Dù không cải thiện, kết quả vẫn cần được công bố và phân tích. Sản phẩm phục vụ tham khảo, không phát lệnh giao dịch.

**Source Evidence:** R1 DEFINE/01–03; R2 §2–3, §7.7; R5 mục 3–6.

**Transition:** Để kiểm chứng câu hỏi đó, cần định nghĩa chính xác đầu vào và đầu ra.

### Slide 03 - Problem Formulation

**Duration:** 00:55

**Main message:** 60 là số phiên nhìn lại; 5 là số phiên dự báo, không phải số feature.

**Objective:** Phân biệt target, features, lookback, forecast horizon và evaluation horizon.

**On-slide Content:**

- Hồi quy có giám sát; feature cơ sở F=1: Close lịch sử.
- Xₜ=[Closeₜ₋₅₉,…,Closeₜ], L=60 phiên giao dịch.
- Single-step: Yₜ=[Closeₜ₊₁]; multi-step: Yₜ=[Closeₜ₊₁,…,Closeₜ₊₅].
- LSTM: X (B,60,1); CNN đổi trục (B,1,60); Y (B,H).
- H=1 hoặc 5; so sánh đa bước trên horizon đánh giá 1…5.

**Visual Direction:** Timeline quá khứ và tương lai có biên origin t rõ ràng.

**Diagram / Chart Specification:** 60 ô input trước/đến t; 5 ô target sau t, gắn h=1…5; tensor ở dưới; B là số mẫu trong batch.

**Speaker Script:**

Tại thời điểm t, tức sau khi phiên giao dịch kết thúc, mô hình chỉ nhận thông tin đã quan sát được. Cửa sổ đầu vào gồm sáu mươi giá Close gần nhất. Sáu mươi là độ dài lịch sử, còn năm là số phiên cần dự báo. Feature là biến mô hình được phép nhìn; ở cấu hình cơ sở chỉ có Close nên số feature bằng một. Target là giá Close tương lai. Đầu ra một bước là một giá trị; đầu ra đa bước là năm giá trị liên tiếp. Khi gom mẫu thành batch, LSTM nhận tensor B, sáu mươi, một. CNN đổi trục để phép tích chập chạy dọc chiều thời gian. Đây là hồi quy giá, không phải phân loại tăng giảm. Horizon đánh giá sẽ báo từng bước từ một đến năm, giúp phân biệt sai số gần và xa.

**Source Evidence:** R2 §4.1–4.3; R3 §5.8; R4 §1.1, §2.3.

**Transition:** Sau hợp đồng bài toán, cần xác định dữ liệu nào có thể đáp ứng nó.

### Slide 04 - Data Understanding

**Duration:** 01:00

**Main message:** Nguồn và phạm vi dữ liệu đã chốt; kích thước và chất lượng thực tế còn cần thu thập.

**Objective:** Làm rõ WHERE, WHEN, dữ liệu thô và features thực dùng.

**On-slide Content:**

- [PLANNED] Yahoo Finance qua yfinance; NVDA, NASDAQ, USD.
- 5 năm gần nhất lấy được; interval=1d: một dòng mỗi phiên.
- Raw: Date, OHLCV, Adj Close; lưu corporate actions để đối chiếu.
- Target và feature cơ sở: Close; auto_adjust=False.
- [NEEDS VERIFICATION: ngày đầu/cuối, số dòng/cột thực tải, missing, duplicate, outlier].

**Visual Direction:** Dataset facts bên trái; raw → selected feature bên phải.

**Diagram / Chart Specification:** OHLCV / Adj Close / actions → chọn lịch sử Close; không vẽ bảng hàng dữ liệu hoặc đường giá giả.

**Speaker Script:**

Nguồn dự kiến là Yahoo Finance thông qua thư viện yfinance, với mã NVDA trên sàn NASDAQ và đơn vị đô la Mỹ. Khoảng thu thập là năm năm gần nhất lấy được tại thời điểm chạy. Interval một ngày có nghĩa mỗi hàng tương ứng một phiên giao dịch, không phải mọi ngày lịch. Các trường OHLCV gồm giá mở cửa, cao nhất, thấp nhất, đóng cửa và khối lượng. Tuy nhiên, có cột trong dữ liệu thô không đồng nghĩa cột đó được đưa vào mô hình. Cấu hình cơ sở chỉ dùng lịch sử Close. Nhóm đã chọn auto_adjust bằng false và lưu thêm Adj Close cùng sự kiện doanh nghiệp để đối chiếu. Close từ Yahoo vẫn có điều chỉnh chia tách, nên không gọi là giá hoàn toàn nguyên gốc. Hiện chưa có snapshot thật; do đó chưa thể công bố số hàng, ngày cuối hoặc chất lượng dữ liệu.

**Source Evidence:** R2 §4.1A–D; R5 mục 5; R6 data; R7 inventory.

**Transition:** Khi tải được dữ liệu, quy trình xử lý phải bảo vệ tập đánh giá ngay từ đầu.

### Slide 05 - Data Preparation

**Duration:** 01:10

**Main message:** Chia trước EDA, học mọi phép biến đổi từ train và giữ nguyên biên ngày.

**Objective:** Giải thích raw → features → tensor, human gate và chống leakage.

**On-slide Content:**

- Tải/cache → kiểm tối thiểu ngày/schema → khóa split 70/15/15.
- EDA trên train → human duyệt missing/duplicate/outlier/features.
- Cleaning từng tập; giữ biên ngày, báo lại counts và gaps.
- MinMaxScaler fit train → transform validation/test → windows.
- Mọi nhãn nằm trọn trong split đích; input chỉ dùng dữ liệu đã có tại origin.

**Visual Direction:** Pipeline hai hàng với điểm dừng human review màu amber, các stage còn lại lavender.

**Diagram / Chart Specification:** Raw → minimal validation → fixed split → train EDA → HUMAN REVIEW → clean/features → scale → X/Y. Mũi tên từ train tới scaler.fit, val/test chỉ tới transform.

**Speaker Script:**

Thứ tự xử lý là một quyết định quan trọng của dự án. Sau khi tải và kiểm tối thiểu để đọc đúng ngày cùng schema, nhóm chia theo thời gian bảy mươi, mười lăm, mười lăm và khóa biên ngày. Chỉ sau đó mới EDA trên train. Những dòng thiếu, trùng hoặc có giá bất thường phải được hiển thị để human xem trước khi duyệt cách xử lý. Một giá vượt IQR chưa chắc là lỗi; có thể đó là biến động thật của thị trường. Policy đã duyệt được áp dụng cho từng tập. Nếu xóa dòng, nhóm giữ biên ngày và báo lại số mẫu, không kéo validation vào train để bù tỷ lệ. MinMaxScaler học min và max trên train rồi dùng lại cho hai tập sau. Cuối cùng tạo cửa sổ, kiểm tra toàn bộ nhãn thuộc đúng split. Lịch sử đầu vào được phép nằm trước biên nếu đã quan sát tại thời điểm dự báo. Cách xử lý cửa sổ đi qua khoảng thiếu phiên còn phải được duyệt sau EDA.

**Source Evidence:** R2 §4.2–4.3; R3 §2, §4.1–4.3; R4 §2.1–2.2.

**Transition:** Từ tensor đã chuẩn bị, hai mạng sẽ xử lý cùng lịch sử theo hai cách khác nhau.

### Slide 06 - Deep Learning Model Design

**Duration:** 01:20

**Main message:** LSTM học theo trình tự; 1D-CNN học mẫu cục bộ theo thời gian; hiệu quả cần thực nghiệm.

**Objective:** Giải thích model architecture và hai cách multi-step gắn với tensor của dự án.

**On-slide Content:**

- [PLANNED] LSTM: 2 lớp, hidden cơ sở 64, dropout 0.2 → bước cuối → Linear(H).
- [PLANNED] CNN: Conv(1→C) → BN/ReLU/Pool → Conv(C→C/2) → BN/ReLU → GAP → Dropout → Linear(H).
- CNN: kernel=3, padding=1; C cơ sở 64; output (B,H).
- Recursive: model H=1 lặp 5 lần, đưa giá dự báo trở lại window.
- Direct multi-output: model H=5 trả cả chuỗi trong một lần.

**Visual Direction:** Hai sơ đồ mạng song song; dưới cùng hai dải Recursive và Direct.

**Diagram / Chart Specification:** CNN MaxPool(2) sau conv đầu, AdaptiveAvgPool(1), Flatten, Dropout(0.2); không bỏ BN/ReLU sau conv thứ hai. LSTM lấy output bước cuối. Recursive không nhận actual bên trong horizon.

**Speaker Script:**

Nhóm xét học sâu vì muốn kiểm tra khả năng học quan hệ phi tuyến từ lịch sử giá, chứ chưa có bằng chứng rằng cách này tốt hơn baseline. LSTM xử lý chuỗi theo trình tự và duy trì trạng thái giữa các bước. Thiết kế cơ sở dùng hai lớp, hidden size sáu mươi tư, dropout không phẩy hai; đầu ra tại bước cuối được chiếu thành một hoặc năm giá. CNN một chiều áp bộ lọc dọc trục thời gian để học mẫu cục bộ. Mạng có hai tầng tích chập, số kênh cơ sở sáu mươi tư rồi ba mươi hai, kết hợp BatchNorm, ReLU và pooling trước lớp dự báo. Cả hai dùng cùng lịch sử Close. Với recursive, model một bước dự báo rồi đưa chính giá dự báo vào cửa sổ để đi tiếp. Không được dùng actual tương lai trong chuỗi năm bước này. Với direct multi-output, model học trả cả năm giá cùng lúc. Recursive có nguy cơ truyền sai số qua từng bước; direct gắn đầu ra với horizon đã huấn luyện. Chưa thể kết luận phương án nào chính xác hoặc nhanh hơn.

**Source Evidence:** R3 §5.7 models; R4 §2.3; R2 F03/F07, §4.2.

**Transition:** Kiến trúc mạng cần được đặt trong một hệ thống xử lý dữ liệu và lưu bằng chứng.

### Slide 07 - System Architecture & Modules

**Duration:** 01:00

**Main message:** Thiết kế chia trách nhiệm rõ; cây thư mục hiện có chưa phải pipeline đã chạy.

**Objective:** Phân biệt system architecture, thiết kế module và implementation status.

**On-slide Content:**

- L0 Foundation: src/utils/, config/ — cấu hình, seed, IO, provenance.
- L1 Data: src/datasets/ — collection, split, EDA, clean, scale, windows.
- L2 Modeling: src/models/, src/training/ — kiến trúc, baseline, training/tuning.
- L3 Inference: src/predict/; L4 Evaluation: src/evaluation/.
- L5 Presentation: Notebook + src/pipeline.py điều phối [PLANNED].
- [IMPLEMENTED] Khung package/config/tài liệu; chưa có module ML thực thi.

**Visual Direction:** Sáu lớp theo DESIGN, trạng thái khung hiện có và code dự kiến dùng nhãn khác nhau.

**Diagram / Chart Specification:** Data → Modeling → Inference → Evaluation → Notebook; Foundation hỗ trợ xuyên suốt. Trên cạnh ghi snapshot, X/Y, checkpoint/scaler, prediction CSV, metrics/plots. Pipeline gọi split trước EDA, truyền policy cho cleaning; không tạo vòng import QA–PREP.

**Speaker Script:**

Model architecture là các lớp bên trong mạng; system architecture là toàn bộ luồng từ nguồn dữ liệu đến kết quả. DESIGN chia hệ thống thành sáu lớp. Foundation cung cấp cấu hình và thông tin truy vết. Data tạo snapshot, split, scaler và windows. Modeling chứa mạng, baseline cùng huấn luyện. Inference tạo dự báo, còn evaluation căn chỉnh bảng giá và tính chỉ số. Notebook là lớp trình diễn; pipeline chỉ điều phối các module, không chứa hết thuật toán. Các stage giao tiếp bằng dữ liệu và artifact có tham chiếu. Ví dụ evaluation đọc prediction CSV thay vì phụ thuộc vào trainer. Cần nhấn mạnh đây là thiết kế mục tiêu. Kiểm tra hiện tại chỉ thấy initializer và README trong src, chưa có collection, trainer hay pipeline thực thi. Vì vậy nhóm không trình bày sơ đồ này như hệ thống đã chạy end-to-end.

**Source Evidence:** R3 §1.2, §2, §3, §4; R7 src/tests inventory; R8 §4.2.

**Transition:** Từ kiến trúc đó, bước tiếp theo là xác định cách huấn luyện và kiểm chứng công bằng.

### Slide 08 - Experiments & Evaluation

**Duration:** 01:25

**Main message:** Chọn bằng validation, khóa lựa chọn rồi mới test trên cùng forecast origins.

**Objective:** Làm rõ ngân sách, baseline, metric và bằng chứng cần thu.

**On-slide Content:**

- 4 study: LSTM/CNN × single-step/Direct-5; 10 trial/study, tối đa 40 trial.
- AdamW; MSE scaled; tối đa 50 epoch/trial, patience=10, batch=32, seed=42.
- Baseline: Linear Regression và ARIMA A (5,1,0), trend='n'.
- Rolling-origin H=5; actual mới chỉ dùng sau khi xuất hiện; không retrain trên test.
- Inverse scaling → MAE/RMSE (USD) chính; MSE (USD²) chi tiết; thêm MAPE/R²/DA.
- [NEEDS VERIFICATION: chưa có bảng metrics, loss curves hoặc model thắng].

**Visual Direction:** Trái: experiment matrix 2×2; phải: timeline rolling-origin và nhóm metric; không dựng bảng số giả.

**Diagram / Chart Specification:** Origin t dự báo t+1…t+5; origin t+1 dùng actual mới quan sát rồi dự báo t+2…t+6. Cùng origins đủ H cho LR/ARIMA/LSTM/CNN. Ghi artifact dự kiến: predictions, metrics, loss/trials/checkpoints.

**Speaker Script:**

Ngân sách đã chốt là bốn study, tương ứng hai họ mạng nhân hai kiểu đầu ra một bước và direct năm bước. Mỗi study tối đa mười trial; recursive dùng lại model một bước nên không mở thêm study. Mỗi trial dùng AdamW, loss MSE trên thang scaled, tối đa năm mươi epoch và early stopping patience mười. Optuna chọn cấu hình theo validation; test chỉ được mở sau khi khóa lựa chọn. Hai baseline là Linear Regression và ARIMA phương án A. ARIMA fit toàn train, khác cửa sổ sáu mươi giá của mạng; nhóm phải công bố khác biệt này. Khi rolling-origin, ARIMA cập nhật trạng thái bằng quan sát mới với refit bằng false, không học lại tham số trên test. Các mô hình được so trên cùng origins có đủ năm nhãn. Trước tính metric, dự báo và actual được đưa về USD. MAE dễ đọc như sai số tuyệt đối trung bình; RMSE nhấn mạnh lỗi lớn. MSE giá gốc có đơn vị USD bình phương, khác loss scaled. Nhóm còn báo MAPE, R bình phương và độ đúng hướng. Hiện chưa có kết quả để khẳng định học sâu cải thiện.

**Source Evidence:** R2 §6.2, §7.2–7.6; R3 §5.7 baseline/trainer/tuning, §6; R4 §2.4, §3.

**Transition:** Để thực hiện kế hoạch kiểm chứng, cần theo dõi mốc công việc và rủi ro.

### Slide 09 - Milestones, Risks & Limitations

**Duration:** 00:55

**Main message:** Tiến độ được xác nhận bằng artifact và kiểm thử, không bằng việc đã viết thiết kế.

**Objective:** Trình bày lộ trình và cách kiểm soát rủi ro quan trọng.

**On-slide Content:**

- Hiện có: tài liệu, config, khung src/tests; chưa xác nhận hoàn thành milestone ML.
- M0–M3: môi trường → thu thập/split → EDA/human review → preprocessing.
- M4–M7: model/training → kiểm single-step/baselines → tuning → multi-step.
- M8–M10: test sau khóa → Notebook/tái lập → bàn giao.
- Leakage → khóa split/scaler train-only; overfit → validation/early stopping.
- API/revision → snapshot/hash; regime shift → phân tích lỗi và giới hạn kết luận.

**Visual Direction:** Timeline 4 nhóm mốc và bảng risk → impact → mitigation tối đa 4 dòng.

**Diagram / Chart Specification:** M5 dùng fixture/train/validation; không đánh dấu test ở M5. M8 mới đánh giá test sau M6–M7. Tất cả mốc ML hiển thị planned, không dùng % hoàn thành.

**Speaker Script:**

DESIGN chia công việc từ M không đến M mười. Trước hết phải kiểm môi trường và tải được snapshot thật, sau đó EDA train và duyệt preprocessing. Tiếp theo mới triển khai model, kiểm pipeline một bước, tuning và đa bước. Test chính thức nằm sau khi khóa model, rồi mới hoàn thiện Notebook và bàn giao. Hiện chưa có bằng chứng hoàn thành các mốc ML này. Rủi ro leakage có thể làm sai số nhìn tốt giả; cách giảm là khóa split và kiểm scaler chỉ học train. Overfit được theo dõi bằng validation, early stopping và baseline. API lỗi hoặc dữ liệu bị sửa cần snapshot có checksum. Thị trường thay đổi có thể khiến quan hệ cũ mất tác dụng, nên phải phân tích sai số theo giai đoạn. Một ticker, mười trial mỗi study và một seed cũng chưa đủ để khái quát cho mọi thị trường.

**Source Evidence:** R3 §6–7; R2 §7.7; R5 mục 10; R7 inventory.

**Transition:** Vậy ở trạng thái hiện tại, đề tài đã có gì và còn phải chứng minh điều gì?

### Slide 10 - Conclusion & Future Work

**Duration:** 01:00

**Main message:** Giá trị hướng tới là phép so sánh dự báo đa bước truy vết được; hiệu quả còn phải chứng minh.

**Objective:** Kết luận đúng mức bằng chứng và nêu bước tiếp theo trong phạm vi.

**On-slide Content:**

- Đã xác lập trong tài liệu: NVDA Close, 60→1/5, LSTM/1D-CNN, LR/ARIMA.
- [PLANNED] Pipeline tái lập: snapshot → model/scaler → predictions → metrics.
- Chưa chứng minh: DL thắng baseline, độ ổn định, tốc độ hoặc hiệu quả đầu tư.
- Tiếp theo: kiểm môi trường → snapshot/EDA review → triển khai/test → thực nghiệm.
- Bàn giao dự kiến: Notebook, checkpoint, bảng so sánh, biểu đồ và phân tích giới hạn.

**Visual Direction:** Ba cột: Đã xác lập / Chưa chứng minh / Bước tiếp theo; kết một câu takeaway.

**Diagram / Chart Specification:** Chuỗi evidence snapshot → split/policy → checkpoint → predictions/metrics. Không dùng huy hiệu success cho model chưa chạy; không mở thêm model family.

**Speaker Script:**

Tóm lại, đề tài đặt một câu hỏi cụ thể: từ sáu mươi giá Close của NVDA, LSTM và CNN một chiều có dự báo năm phiên tới tốt hơn Linear Regression và ARIMA hay không. Phần đã xác lập là hợp đồng dữ liệu, thiết kế mạng, ngân sách thí nghiệm và cách đánh giá có kiểm soát thời gian. Đó là kết quả thiết kế, chưa phải bằng chứng mô hình dự báo tốt. Dự án hiện chưa chứng minh cải thiện sai số, tốc độ, độ ổn định hay hiệu quả đầu tư. Công việc tiếp theo là kiểm môi trường, lấy snapshot, EDA và duyệt policy trước khi triển khai, kiểm thử rồi chạy thí nghiệm. Sản phẩm kỳ vọng gồm Notebook demo, checkpoint đi kèm scaler, dự báo theo ngày và bảng sai số có thể truy ngược về run. Hướng mở rộng feature chỉ xem xét sau EDA và được duyệt. Thông điệp cuối là: dự báo có giá trị nghiên cứu khi đi cùng quy trình kiểm chứng đáng tin. Xin cảm ơn thầy cô và các bạn.

**Source Evidence:** R2 §4.4, §7.6–7.7; R3 §6; R4 §3; R7 inventory.

**Transition:** Kết thúc phần trình bày 10 phút; chuyển sang Q&A ngoài ngân sách.

## 4. Complete 10-Minute Speaker Script

Bài nói dưới đây ghép nguyên phần Speaker Script của 10 slide và nối bằng Transition. Không thêm facts mới. Mốc thời gian là ngân sách tập nói, không phải kết quả đo giọng đọc; cần rehearsal và điều chỉnh nhịp/ngắt theo sơ đồ để đạt 10 phút, không đọc dồn chữ.

**00:00–00:20 · Slide 01 — Project Introduction**

Kính chào thầy cô và các bạn. Đề tài của nhóm là dự báo giá cổ phiếu đa bước bằng LSTM và CNN một chiều, thực nghiệm trên NVIDIA. Trong mười phút, nhóm trình bày từ bài toán đến thiết kế kiểm chứng. Hiện dự án chưa có kết quả huấn luyện để kết luận mô hình nào tốt hơn.

Trước hết, vì sao cần nghiên cứu dự báo nhiều phiên?

**00:20–01:15 · Slide 02 — Problem Understanding**

Vấn đề cụ thể là chuyển lịch sử giá thành một chuỗi dự báo ngắn hạn và kiểm tra sai số của chuỗi đó. Một con số cho ngày mai chưa cho thấy diễn biến của cả năm phiên tiếp theo. Người dùng định hướng là nhà đầu tư cá nhân và chuyên viên phân tích, nhưng bài này được thực hiện trong khuôn khổ nghiên cứu học phần. Giá cổ phiếu chịu ảnh hưởng của các sự kiện chưa xuất hiện trong lịch sử đầu vào. Vì vậy, nhóm không giả định mạng học sâu chắc chắn dự báo tốt. Câu hỏi là trên cùng dữ liệu kiểm thử, LSTM hoặc CNN có giảm MAE và RMSE so với Linear Regression và ARIMA hay không. Dù không cải thiện, kết quả vẫn cần được công bố và phân tích. Sản phẩm phục vụ tham khảo, không phát lệnh giao dịch.

Để kiểm chứng câu hỏi đó, cần định nghĩa chính xác đầu vào và đầu ra.

**01:15–02:10 · Slide 03 — Problem Formulation**

Tại thời điểm t, tức sau khi phiên giao dịch kết thúc, mô hình chỉ nhận thông tin đã quan sát được. Cửa sổ đầu vào gồm sáu mươi giá Close gần nhất. Sáu mươi là độ dài lịch sử, còn năm là số phiên cần dự báo. Feature là biến mô hình được phép nhìn; ở cấu hình cơ sở chỉ có Close nên số feature bằng một. Target là giá Close tương lai. Đầu ra một bước là một giá trị; đầu ra đa bước là năm giá trị liên tiếp. Khi gom mẫu thành batch, LSTM nhận tensor B, sáu mươi, một. CNN đổi trục để phép tích chập chạy dọc chiều thời gian. Đây là hồi quy giá, không phải phân loại tăng giảm. Horizon đánh giá sẽ báo từng bước từ một đến năm, giúp phân biệt sai số gần và xa.

Sau hợp đồng bài toán, cần xác định dữ liệu nào có thể đáp ứng nó.

**02:10–03:10 · Slide 04 — Data Understanding**

Nguồn dự kiến là Yahoo Finance thông qua thư viện yfinance, với mã NVDA trên sàn NASDAQ và đơn vị đô la Mỹ. Khoảng thu thập là năm năm gần nhất lấy được tại thời điểm chạy. Interval một ngày có nghĩa mỗi hàng tương ứng một phiên giao dịch, không phải mọi ngày lịch. Các trường OHLCV gồm giá mở cửa, cao nhất, thấp nhất, đóng cửa và khối lượng. Tuy nhiên, có cột trong dữ liệu thô không đồng nghĩa cột đó được đưa vào mô hình. Cấu hình cơ sở chỉ dùng lịch sử Close. Nhóm đã chọn auto_adjust bằng false và lưu thêm Adj Close cùng sự kiện doanh nghiệp để đối chiếu. Close từ Yahoo vẫn có điều chỉnh chia tách, nên không gọi là giá hoàn toàn nguyên gốc. Hiện chưa có snapshot thật; do đó chưa thể công bố số hàng, ngày cuối hoặc chất lượng dữ liệu.

Khi tải được dữ liệu, quy trình xử lý phải bảo vệ tập đánh giá ngay từ đầu.

**03:10–04:20 · Slide 05 — Data Preparation**

Thứ tự xử lý là một quyết định quan trọng của dự án. Sau khi tải và kiểm tối thiểu để đọc đúng ngày cùng schema, nhóm chia theo thời gian bảy mươi, mười lăm, mười lăm và khóa biên ngày. Chỉ sau đó mới EDA trên train. Những dòng thiếu, trùng hoặc có giá bất thường phải được hiển thị để human xem trước khi duyệt cách xử lý. Một giá vượt IQR chưa chắc là lỗi; có thể đó là biến động thật của thị trường. Policy đã duyệt được áp dụng cho từng tập. Nếu xóa dòng, nhóm giữ biên ngày và báo lại số mẫu, không kéo validation vào train để bù tỷ lệ. MinMaxScaler học min và max trên train rồi dùng lại cho hai tập sau. Cuối cùng tạo cửa sổ, kiểm tra toàn bộ nhãn thuộc đúng split. Lịch sử đầu vào được phép nằm trước biên nếu đã quan sát tại thời điểm dự báo. Cách xử lý cửa sổ đi qua khoảng thiếu phiên còn phải được duyệt sau EDA.

Từ tensor đã chuẩn bị, hai mạng sẽ xử lý cùng lịch sử theo hai cách khác nhau.

**04:20–05:40 · Slide 06 — Deep Learning Model Design**

Nhóm xét học sâu vì muốn kiểm tra khả năng học quan hệ phi tuyến từ lịch sử giá, chứ chưa có bằng chứng rằng cách này tốt hơn baseline. LSTM xử lý chuỗi theo trình tự và duy trì trạng thái giữa các bước. Thiết kế cơ sở dùng hai lớp, hidden size sáu mươi tư, dropout không phẩy hai; đầu ra tại bước cuối được chiếu thành một hoặc năm giá. CNN một chiều áp bộ lọc dọc trục thời gian để học mẫu cục bộ. Mạng có hai tầng tích chập, số kênh cơ sở sáu mươi tư rồi ba mươi hai, kết hợp BatchNorm, ReLU và pooling trước lớp dự báo. Cả hai dùng cùng lịch sử Close. Với recursive, model một bước dự báo rồi đưa chính giá dự báo vào cửa sổ để đi tiếp. Không được dùng actual tương lai trong chuỗi năm bước này. Với direct multi-output, model học trả cả năm giá cùng lúc. Recursive có nguy cơ truyền sai số qua từng bước; direct gắn đầu ra với horizon đã huấn luyện. Chưa thể kết luận phương án nào chính xác hoặc nhanh hơn.

Kiến trúc mạng cần được đặt trong một hệ thống xử lý dữ liệu và lưu bằng chứng.

**05:40–06:40 · Slide 07 — System Architecture & Modules**

Model architecture là các lớp bên trong mạng; system architecture là toàn bộ luồng từ nguồn dữ liệu đến kết quả. DESIGN chia hệ thống thành sáu lớp. Foundation cung cấp cấu hình và thông tin truy vết. Data tạo snapshot, split, scaler và windows. Modeling chứa mạng, baseline cùng huấn luyện. Inference tạo dự báo, còn evaluation căn chỉnh bảng giá và tính chỉ số. Notebook là lớp trình diễn; pipeline chỉ điều phối các module, không chứa hết thuật toán. Các stage giao tiếp bằng dữ liệu và artifact có tham chiếu. Ví dụ evaluation đọc prediction CSV thay vì phụ thuộc vào trainer. Cần nhấn mạnh đây là thiết kế mục tiêu. Kiểm tra hiện tại chỉ thấy initializer và README trong src, chưa có collection, trainer hay pipeline thực thi. Vì vậy nhóm không trình bày sơ đồ này như hệ thống đã chạy end-to-end.

Từ kiến trúc đó, bước tiếp theo là xác định cách huấn luyện và kiểm chứng công bằng.

**06:40–08:05 · Slide 08 — Experiments & Evaluation**

Ngân sách đã chốt là bốn study, tương ứng hai họ mạng nhân hai kiểu đầu ra một bước và direct năm bước. Mỗi study tối đa mười trial; recursive dùng lại model một bước nên không mở thêm study. Mỗi trial dùng AdamW, loss MSE trên thang scaled, tối đa năm mươi epoch và early stopping patience mười. Optuna chọn cấu hình theo validation; test chỉ được mở sau khi khóa lựa chọn. Hai baseline là Linear Regression và ARIMA phương án A. ARIMA fit toàn train, khác cửa sổ sáu mươi giá của mạng; nhóm phải công bố khác biệt này. Khi rolling-origin, ARIMA cập nhật trạng thái bằng quan sát mới với refit bằng false, không học lại tham số trên test. Các mô hình được so trên cùng origins có đủ năm nhãn. Trước tính metric, dự báo và actual được đưa về USD. MAE dễ đọc như sai số tuyệt đối trung bình; RMSE nhấn mạnh lỗi lớn. MSE giá gốc có đơn vị USD bình phương, khác loss scaled. Nhóm còn báo MAPE, R bình phương và độ đúng hướng. Hiện chưa có kết quả để khẳng định học sâu cải thiện.

Để thực hiện kế hoạch kiểm chứng, cần theo dõi mốc công việc và rủi ro.

**08:05–09:00 · Slide 09 — Milestones, Risks & Limitations**

DESIGN chia công việc từ M không đến M mười. Trước hết phải kiểm môi trường và tải được snapshot thật, sau đó EDA train và duyệt preprocessing. Tiếp theo mới triển khai model, kiểm pipeline một bước, tuning và đa bước. Test chính thức nằm sau khi khóa model, rồi mới hoàn thiện Notebook và bàn giao. Hiện chưa có bằng chứng hoàn thành các mốc ML này. Rủi ro leakage có thể làm sai số nhìn tốt giả; cách giảm là khóa split và kiểm scaler chỉ học train. Overfit được theo dõi bằng validation, early stopping và baseline. API lỗi hoặc dữ liệu bị sửa cần snapshot có checksum. Thị trường thay đổi có thể khiến quan hệ cũ mất tác dụng, nên phải phân tích sai số theo giai đoạn. Một ticker, mười trial mỗi study và một seed cũng chưa đủ để khái quát cho mọi thị trường.

Vậy ở trạng thái hiện tại, đề tài đã có gì và còn phải chứng minh điều gì?

**09:00–10:00 · Slide 10 — Conclusion & Future Work**

Tóm lại, đề tài đặt một câu hỏi cụ thể: từ sáu mươi giá Close của NVDA, LSTM và CNN một chiều có dự báo năm phiên tới tốt hơn Linear Regression và ARIMA hay không. Phần đã xác lập là hợp đồng dữ liệu, thiết kế mạng, ngân sách thí nghiệm và cách đánh giá có kiểm soát thời gian. Đó là kết quả thiết kế, chưa phải bằng chứng mô hình dự báo tốt. Dự án hiện chưa chứng minh cải thiện sai số, tốc độ, độ ổn định hay hiệu quả đầu tư. Công việc tiếp theo là kiểm môi trường, lấy snapshot, EDA và duyệt policy trước khi triển khai, kiểm thử rồi chạy thí nghiệm. Sản phẩm kỳ vọng gồm Notebook demo, checkpoint đi kèm scaler, dự báo theo ngày và bảng sai số có thể truy ngược về run. Hướng mở rộng feature chỉ xem xét sau EDA và được duyệt. Thông điệp cuối là: dự báo có giá trị nghiên cứu khi đi cùng quy trình kiểm chứng đáng tin. Xin cảm ơn thầy cô và các bạn.

Kết thúc phần trình bày 10 phút; chuyển sang Q&A ngoài ngân sách.

### Timing Plan

| Slide | Topic | Duration | Cumulative |
|---|---|---|---|
| 01 | Project Introduction | 00:20 | 00:20 |
| 02 | Problem Understanding | 00:55 | 01:15 |
| 03 | Problem Formulation | 00:55 | 02:10 |
| 04 | Data Understanding | 01:00 | 03:10 |
| 05 | Data Preparation | 01:10 | 04:20 |
| 06 | Deep Learning Model Design | 01:20 | 05:40 |
| 07 | System Architecture & Modules | 01:00 | 06:40 |
| 08 | Experiments & Evaluation | 01:25 | 08:05 |
| 09 | Milestones, Risks & Limitations | 00:55 | 09:00 |
| 10 | Conclusion & Future Work | 01:00 | 10:00 |
| **TOTAL** | **10 slides; Q&A ngoài ngân sách** | **10:00** | **10:00** |

## 5. Technical Accuracy Checklist

Checklist này xác nhận **nội dung đã đối chiếu**, không xác nhận pipeline hoặc thí nghiệm đã chạy.

- [x] Target là Close tương lai; feature cơ sở là lịch sử Close.
- [x] Lookback60 tách biệt horizon1/5 và bước đánh giá1…5.
- [x] Raw OHLCV không được gọi là toàn bộ features của mạng.
- [x] Split70/15/15 trước EDA, giữ biên ngày; policy/scaler train-only.
- [x] EDA/human review trước quyết định cleaning/feature mở rộng.
- [x] LSTM và CNN đúng thiết kế; CNN convolve trên thời gian.
- [x] Recursive không dùng actual trong horizon; direct trả5 bước.
- [x] Baseline LR/ARIMA A, không thêm Naive.
- [x] 4 study×10 trial; AdamW, MSE scaled,50 epoch/patience10.
- [x] Test sau khóa lựa chọn, origins chung, actual mới không đồng nghĩa retrain.
- [x] Metrics inverse-scaled; phân biệt USD với USD² và MSE scaled.
- [x] Không bịa dataset dimensions, kết quả, model winner hoặc benchmark.
- [x] Kiến trúc module mục tiêu phân biệt với code hiện có.
- [x] Milestones/rủi ro là kế hoạch; không đánh dấu ML completed thiếu evidence.
- [x] Đúng10 slide và tổng ngân sách600 giây.
- [x] Speaker script tổng hợp khớp notes và transitions từng slide.
- [x] Tên mới/tiêu đề phụ đúng human; giữ file hiện tại theo lựa chọn human.
- [ ] Chưa thu thập snapshot, chạy ML, đánh giá test hoặc xác minh Kaggle trong task này.
- [ ] Chưa đo thời gian nói thực; cần rehearsal trước trình bày.
- [ ] Chưa áp dụng nội dung mới vào HTML hoặc kiểm layout10 slide.

## 6. Presentation Design Guidelines

Tham chiếu [DESIGN_TOKENS.md](DESIGN_TOKENS.md); tên thương hiệu cũ trong tokens không áp dụng cho tiêu đề mới. Không đổi tokens ở task này.

| Vai trò | Màu |
|---|---|
| Primary Violet | #7A2CFF |
| Electric Purple | #B84DFF |
| Soft Purple | #E097FF |
| Lavender | #E3CFFF |
| Background | #FAF7FF |
| Surface | #FFFFFF |
| Deep Purple | #160A29 |
| Dark Purple | #211335 |
| Primary Text | #111111 |
| Secondary Text | #716B7D |
| Border | #EAE3F5 |

- Gradient chính: #7A2CFF → #B84DFF. Gradient mềm: #B84DFF → #E097FF → #FAF7FF.
- Light Mode; nền white/lavender có phân vùng, chữ tối; tím dùng để nhấn và dẫn mắt.
- Font đề xuất từ tokens: Plus Jakarta Sans cho heading, Inter cho body, fallback system sans. Chưa coi font assets đã có.
- Khung16:9; giá trị khởi đầu1280×720, safe margin56px ngang/40px dọc, gap24px. Heading44px/body24px; ưu tiên rút chữ thay vì thu nhỏ.
- Tên dài ở cover được xuống dòng có chủ đích, giữ nguyên nguyên văn; tiêu đề phụ đứng riêng. Không tạo logo hoặc nhét tên đầy đủ vào mọi footer.
- Một slide một trọng tâm. Dùng timeline cho window/origin; sơ đồ lớp cho architecture; experiment matrix cho studies; risk table cho tác động/mitigation.
- Nét mũi tên và nhãn có nghĩa dữ liệu; chiều thời gian nhất quán trái→phải; human gate dễ nhận biết.
- Chart tương lai cần trục/ngày/đơn vị, nguồn run và step/origin rõ. Không dựng đường NVDA, loss curve hoặc cột performance bằng dữ liệu giả.
- Series mapping đề xuất: Actual #211335, LSTM #7A2CFF, CNN #1D4ED8, LR #716B7D, ARIMA #A16207; thêm nhãn/nét để không chỉ dựa màu.
- Chỉ dùng glass/ánh sáng ở hình phụ; không blur chữ hoặc dữ liệu. Không dùng neon dày,3D không cần thiết hoặc nền tranh giành nội dung.
- Nhãn trạng thái bằng chữ: [PLANNED], [IMPLEMENTED], [NEEDS VERIFICATION: …]; tím không đồng nghĩa kết quả đạt.
- Kiểm contrast và xuống dòng trên trình duyệt khi làm HTML; không claim accessibility/layout đã đạt ở task Markdown.

## 7. References & Source Traceability

Đường dẫn dưới đây tương đối với chính file này. Đây là **evidence nội bộ**, không phải trích dẫn học thuật chứng minh hiệu quả dự báo.

| ID | Nguồn đã kiểm tra | Claim / vị trí dùng |
|---|---|---|
| R1 | [report/problem_definition_5min.md](../report/problem_definition_5min.md) | DEFINE/01–03: vấn đề, user,60→5; DESIGN/04–10: mở rộng architecture/workflow; cấu trúc cũ được đối chiếu R3 |
| R2 | [DEFINE.md](../DEFINE.md) | §2–4 task/data/split/IO; §5 phạm vi; §6.2 training/tuning; §7 metrics/protocol/limitations |
| R3 | [DESIGN.md](../DESIGN.md) | §1.2 lớp; §2 modules; §3 folder; §4 fixed flow; §5.7 mạng/ARIMA/training; §5.8 shapes; §6 milestones; §7 risks |
| R4 | [walkthrough.md](../walkthrough.md) | §1 context; §2.1 split/EDA; §2.3 CNN/ARIMA A; §2.4 training; §3 bảng chưa có kết quả |
| R5 | [DESCRIPTION.md](../DESCRIPTION.md) | mục3 user,4 objectives,5 data,6 scope,8 deliverables,9 evaluation,10 timeline |
| R6 | [config/default_config.yaml](../config/default_config.yaml), [requirements.txt](../requirements.txt) | Defaults50/10,batch32,seed42,L60/H5,model base; requirements lower bounds và chưa có Optuna |
| R7 | [src/__init__.py](../src/__init__.py), [tests/__init__.py](../tests/__init__.py), inventory src/tests/data/notebooks/outputs | Khung package/README, outputs/runs chỉ placeholder; chưa thấy module ML hoặc kết quả. Tồn tại file không phải bằng chứng execution |
| R8 | [README.md](../README.md), [AGENTS.md](../AGENTS.md) | README §4.2 xác nhận chưa có training/eval/predict; AGENTS quy tắc train-only và số liệu thật |
| R9 | Chỉ dẫn human trong chat hiện tại | Tên mới + tiêu đề phụ; chọn soạn lại prompt mới nhưng cập nhật file hiện tại; ưu tiên hơn tên/đường dẫn trong attachment |
| R10 | [DESIGN_TOKENS.md](DESIGN_TOKENS.md) | Palette xác nhận, typography/layout đề xuất, chart rules |
| R11 | [.agents/skills/documentation-and-adrs/SKILL.md](../.agents/skills/documentation-and-adrs/SKILL.md) | Đã đọc; ghi lý do, trạng thái và discrepancy ngay trong file, không tạo ADR mới |
| R12 | [.agents/skills/time-series-dl-pipeline/SKILL.md](../.agents/skills/time-series-dl-pipeline/SKILL.md) | Đã đọc; tham khảo anti-leakage/tensors/evaluation; yêu cầu project ưu tiên các gợi ý generic trái scope |

**Discovery:** tài liệu chính đều tìm thấy đúng root/report nêu trên; file workflow thực là `walkthrough.md`. Skills thực tế nằm trong `.agents/skills/`; không có `.agent/` hoặc `.codex/` trong project ở lượt kiểm tra. Không có `pyproject.toml`; dùng `requirements.txt` hiện có. Thư mục code thật dùng `src/datasets/`, không lấy `src/data/` trong draft làm bằng chứng implementation.

**External academic references:** chưa bổ sung paper/web ở lượt này. Nội dung chỉ mô tả các lựa chọn đã có và câu hỏi nghiên cứu; không dùng citations nội bộ để tuyên bố LSTM/CNN hiệu quả hơn. Nếu cần slide literature review, phải có phạm vi và nguồn học thuật xác minh riêng.

**Final verification boundary:** checklist/nguồn kiểm chứng nội dung tài liệu; không chứng minh dataset đã tải, tests ML đã pass, model đã train hoặc HTML đã đồng bộ. Các tài liệu khác vẫn giữ nguyên trong lượt chỉnh sửa này.
