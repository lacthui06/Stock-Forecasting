# -*- coding: utf-8 -*-
"""Master LaTeX Report Generator for StockVision (CTR.VN): UTH Academic Template, Portrait Tables & Natural Flow."""

from pathlib import Path

LATEX_CODE = r"""\documentclass[12pt,a4paper]{article}
\usepackage{fontspec}
\setmainfont{cmunrm.otf}[
    BoldFont = cmunbx.otf,
    ItalicFont = cmunti.otf,
    BoldItalicFont = cmunbi.otf
]
\setmonofont{cmuntt.otf}
\usepackage[vietnamese,provide=*]{babel}
\usepackage{geometry}
\geometry{a4paper, top=2.2cm, bottom=2.2cm, left=2.1cm, right=2.1cm}
\usepackage{graphicx}
\graphicspath{{figures/}{../../outputs/published/plots/}{../../outputs/published/eda/}}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{tabularx}
\usepackage{array}
\usepackage{longtable}
\usepackage{listings}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\def\UrlBreaks{\do\/\do-\do\_\do.\do?}
\usepackage{float}
\usepackage{caption}
\usepackage{setspace}
\setstretch{1.5}
\usepackage{indentfirst}
\setlength{\parindent}{1.0cm}
\setlength{\parskip}{5pt}
\hyphenpenalty=10000
\exhyphenpenalty=10000
\sloppy
\usepackage{tikz}
\usetikzlibrary{calc}
\usepackage{tocloft}
\usepackage{titlesec}
\usepackage{enumitem}

% ==========================================
% BANG MAU & CAU HINH HYPERLINK
% ==========================================
\definecolor{darkblue}{HTML}{023E73}
\definecolor{codegreen}{rgb}{0,0.6,0}
\definecolor{codegray}{rgb}{0.5,0.5,0.5}
\definecolor{codepurple}{rgb}{0.58,0,0.82}
\definecolor{backcolour}{rgb}{0.95,0.95,0.92}

\hypersetup{
    colorlinks=true,
    linkcolor=darkblue,
    filecolor=darkblue,
    urlcolor=darkblue,
    citecolor=darkblue,
}

% ==========================================
% CAU HINH BANG BIEU DOC (PORTRAIT), RO RANG
% ==========================================
\renewcommand{\arraystretch}{1.28}
\setlength{\tabcolsep}{4.5pt}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcommand{\chdr}[1]{\begin{tabular}[c]{@{}>{\bfseries}c@{}}#1\end{tabular}}
\captionsetup[table]{position=top, font={bf,normalsize}, skip=6pt}
\captionsetup[figure]{position=bottom, font={bf,normalsize}, skip=6pt}

% ==========================================
% DINH DANG MUC LUC (TOC / LOF / LOT)
% ==========================================
\setlength{\cftsecnumwidth}{1.2cm}
\setlength{\cftsubsecnumwidth}{1.5cm}
\renewcommand{\cftfigpresnum}{Hình~}
\renewcommand{\cfttabpresnum}{Bảng~}
\setlength{\cftfignumwidth}{2.4cm}
\setlength{\cfttabnumwidth}{2.4cm}

\renewcommand{\contentsname}{MỤC LỤC}
\renewcommand{\listfigurename}{DANH MỤC HÌNH ẢNH}
\renewcommand{\listtablename}{DANH MỤC BẢNG BIỂU}
\renewcommand{\figurename}{Hình}
\renewcommand{\tablename}{Bảng}

% ==========================================
% PHAN CAP TIEU DE (TITLESEC)
% ==========================================
\titleformat{\section}
  {\normalfont\Large\bfseries\color{darkblue}\centering}{\thesection}{0.8em}{}
\titleformat{\subsection}
  {\normalfont\large\bfseries\color{darkblue}}{\thesubsection}{0.8em}{}
\titleformat{\subsubsection}
  {\normalfont\normalsize\bfseries}{\thesubsubsection}{0.8em}{}

% ==========================================
% KHUNG VIEN DOI TIKZ CAN DEU HAI BEN TRANG A4
% ==========================================
\newcommand{\drawuthborder}{
    \begin{tikzpicture}[remember picture, overlay]
        \draw[line width=1.8pt, color=black]
            ($(current page.north west) + (15mm,-15mm)$)
            rectangle
            ($(current page.south east) + (-15mm,15mm)$);
        \draw[line width=0.6pt, color=black]
            ($(current page.north west) + (16.5mm,-16.5mm)$)
            rectangle
            ($(current page.south east) + (-16.5mm,16.5mm)$);
    \end{tikzpicture}
}

% ==========================================
% METADATA DE TAI
% ==========================================
\newcommand{\UnivName}{TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP. HỒ CHÍ MINH}
\newcommand{\InstituteName}{VIỆN ĐÀO TẠO CHẤT LƯỢNG CAO -- KHOA CÔNG NGHỆ THÔNG TIN}
\newcommand{\ReportType}{PROJECT REPORT}
\newcommand{\ProjectTitle}{STOCK PRICE FORECASTING}
\newcommand{\SubTitle}{Multi-Step Extension: Dự báo giá cổ phiếu CTR.VN bằng LSTM và 1D-CNN ($L = 5$, $H \in \{1, 5, 7\}$)}
\newcommand{\CourseName}{Học Sâu (Deep Learning)}
\newcommand{\InstructorName}{PhD. Nguyễn Thị Khánh Tiên}
\newcommand{\LocationDate}{TP. Hồ Chí Minh, tháng 11 năm 2026}
\newcommand{\code}[1]{\url{#1}}

% ==========================================
% CAU HINH HIEN THI MA NGUON (LISTINGS)
% ==========================================
\lstdefinestyle{mystyle}{
    backgroundcolor=\color{backcolour},
    commentstyle=\color{codegreen},
    keywordstyle=\bfseries\color{darkblue},
    numberstyle=\tiny\color{codegray},
    stringstyle=\color{codepurple},
    basicstyle=\ttfamily\footnotesize,
    breakatwhitespace=false,
    breaklines=true,
    captionpos=b,
    keepspaces=true,
    numbers=left,
    numbersep=5pt,
    showspaces=false,
    showstringspaces=false,
    showtabs=false,
    tabsize=2
}
\lstset{style=mystyle}

\begin{document}

% ==========================================
% 1. TRANG BIA CHINH (CAN DEU 2 BEN TUYET DOI)
% ==========================================
\begin{titlepage}
    \drawuthborder
    \setlength{\parindent}{0pt}
    \centering
    {\fontsize{12.5}{15.5}\bfseries \UnivName \par}
    {\fontsize{11.5}{14.5}\bfseries \InstituteName \par}
    \vspace{0.5cm}

    \includegraphics[width=10.5cm]{uth_logo.png}\par
    \vspace{0.5cm}

    {\fontsize{16}{20}\bfseries \ReportType \par}
    \vspace{0.35cm}

    {\fontsize{20}{24}\bfseries\color{darkblue} \ProjectTitle \par}
    \vspace{0.25cm}

    {\fontsize{12.5}{16.5}\normalfont \SubTitle \par}
    \vspace{0.45cm}

    {\fontsize{12}{15}\normalfont Học phần: \textbf{\CourseName}\par}
    \vspace{0.35cm}

    {\fontsize{12}{15}\bfseries Giảng viên hướng dẫn: \InstructorName\par}
    \vspace{0.25cm}
    {\fontsize{12}{15}\bfseries Nhóm thực hiện: Nhóm 10\par}
    \vspace{0.25cm}

    \begingroup
    \renewcommand{\arraystretch}{1.24}
    \fontsize{11}{13.5}\selectfont
    \begin{tabular}{|>{\centering\arraybackslash}p{3.4cm}|p{6.2cm}|>{\centering\arraybackslash}p{2.8cm}|}
        \hline
        \textbf{MSSV} & \centering\textbf{Họ và tên} & \textbf{Đóng góp (\%)} \\
        \hline
        089206000860 & Thái Anh Lạc & 100\% \\
        089206021006 & Ngô Quốc Kiệt & 70\% \\
        077306002564 & Nguyễn Thị Minh Thư & 70\% \\
        049206015733 & Huỳnh Phúc Thành & 70\% \\
        051206000456 & Nguyễn Tăng Thành & 70\% \\
        058206001232 & Nguyễn Ngọc Tiến Đạt & 70\% \\
        067206006450 & Phạm Xuân Thường & 88\% \\
        \hline
    \end{tabular}
    \endgroup

    \vfill
    {\fontsize{12}{15}\bfseries \LocationDate \par}
\end{titlepage}

% ==========================================
% 2. CAC TRANG DAU LA MA (FRONT MATTER)
% ==========================================
\newpage
\pagenumbering{roman}
\setcounter{page}{1}

% --- LOI CAM DOAN ---
\section*{LỜI CAM ĐOAN}
\addcontentsline{toc}{section}{Lời Cam Đoan}

Nhóm tác giả xin cam đoan toàn bộ nội dung báo cáo với đề tài \textbf{``\ReportType{} -- \ProjectTitle''} (cùng phần mở rộng \textit{Multi-Step Extension}) là kết quả nghiên cứu, thiết kế kiến trúc phần mềm và triển khai thực nghiệm độc lập của nhóm dưới sự hướng dẫn chuyên môn của \textbf{\InstructorName}. Mọi dữ liệu lịch sử (\texttt{CTR.VN}), công thức biến đổi đặc trưng, thiết lập siêu tham số, nhật ký huấn luyện từng epoch, kiểm định chéo walk-forward và số liệu đo hiệu năng phần cứng trong báo cáo đều được trích xuất trực tiếp từ các tệp log và artifact thực tế tại thư mục \texttt{outputs/published/}, tuyệt đối không sao chép hay chỉnh sửa số liệu trái quy định học thuật.

Mọi tài liệu tham khảo, thư viện mã nguồn mở và nguồn dữ liệu chuẩn từ bên thứ ba đều được trích dẫn đầy đủ tại danh mục tài liệu tham khảo. Nhóm thực hiện chịu hoàn toàn trách nhiệm trước giảng viên và Nhà trường về tính xác thực của mã nguồn cũng như nội dung khoa học trình bày trong báo cáo này.

\vspace{1.2cm}
\begin{flushright}
    \textit{\LocationDate}\\[0.25cm]
    \textbf{Đại diện nhóm thực hiện}\\[1.4cm]
    \textit{Thái Anh Lạc}
\end{flushright}

% --- LOI CAM ON ---
\newpage
\section*{LỜI CẢM ƠN}
\addcontentsline{toc}{section}{Lời Cảm Ơn}

Lời đầu tiên, nhóm thực hiện xin bày tỏ lòng biết ơn sâu sắc tới \textbf{\InstructorName} đã tận tình giảng dạy, truyền đạt kiến thức nền tảng về mạng nơ-ron hồi quy, mạng tích chập một chiều cũng như tư duy phản biện về kỷ luật chống rò rỉ dữ liệu (\textit{Anti-Leakage}) trong dự báo chuỗi thời gian tài chính suốt học phần \textbf{\CourseName}.

Nhóm cũng xin trân trọng cảm ơn quý thầy cô thuộc \InstituteName{} tại \UnivName{} đã tạo điều kiện thuận lợi về học liệu và môi trường nghiên cứu để nhóm hoàn thiện quy trình khép kín từ phân tích khám phá dữ liệu, kỹ thuật đặc trưng, huấn luyện đối chứng đến đóng gói giao diện tương tác Streamlit.

Cuối cùng, nhóm cảm ơn gia đình, bạn bè và các thành viên đã phối hợp, phản biện lẫn nhau trong suốt quá trình thực nghiệm. Dù đã nỗ lực kiểm tra chéo toàn bộ số liệu và thực hiện kiểm thử tự động, báo cáo khó tránh khỏi những giới hạn nhất định do đặc thù chuỗi đơn mã và nhiễu thị trường. Nhóm rất mong nhận được ý kiến đóng góp từ cô để hoàn thiện hệ thống sâu sắc hơn.

\vspace{1.2cm}
\begin{flushright}
    \textit{\LocationDate}\\[0.25cm]
    \textbf{Nhóm sinh viên thực hiện}\\[1.4cm]
    \textit{Thái Anh Lạc cùng các thành viên}
\end{flushright}

% --- TOM TAT NOI DUNG ---
\newpage
\section*{TÓM TẮT NỘI DUNG}
\addcontentsline{toc}{section}{Tóm Tắt Nội Dung}

Báo cáo trình bày quy trình thiết kế, triển khai và kiểm chứng thực nghiệm hệ thống \textbf{StockVision} nhằm dự báo giá đóng cửa (\texttt{Close}, đơn vị VND) của cổ phiếu Tổng Công ty Cổ phần Công trình Viettel (\texttt{CTR.VN} -- Sàn HOSE, biên độ trần/sàn $\pm 7\%$). Bộ dữ liệu chuẩn gồm \textbf{1.238 phiên giao dịch} từ ngày 23/02/2022 đến 20/11/2026, được phân chia nghiêm ngặt theo trục thời gian (không xáo trộn) thành \textbf{866 phiên Train} (70\%), \textbf{185 phiên Validation} (15\%) và \textbf{187 phiên Holdout Test} (15\%). Với cửa sổ nhìn lại cố định $L = 5$ phiên (trọn vẹn một tuần giao dịch trên HOSE), bốn lớp mô hình gồm \textbf{Linear Regression}, \textbf{ARIMA(5,1,0)}, \textbf{LSTM} (\texttt{LSTMForecaster}, 2 tầng ẩn, \texttt{hidden\_dim=32}) và \textbf{1D-CNN} (\texttt{CNN1DForecaster}, \texttt{channels=32}, \texttt{kernel\_size=3}) được đối đầu trực tiếp trên ba chân trời dự báo $H \in \{1, 5, 7\}$.

Trên mặt bằng biểu diễn đầu vào, kiểm định Augmented Dickey-Fuller (ADF) trên tập Train xác nhận chuỗi giá gốc \texttt{Close} không dừng $I(1)$ ($p = 0{,}6510$), trong khi sai phân bậc nhất và tỷ suất sinh lời logarit (\texttt{log\_return}) đạt tính dừng mạnh $I(0)$ ($p < 0{,}0001$). Phân tích ma trận tương quan 9$\times$9 chứng minh bốn cột giá \texttt{Open}, \texttt{High}, \texttt{Low}, \texttt{Close} đa cộng tuyến gần như tuyệt đối ($r \approx 1{,}00$), từ đó hệ thống rút gọn bốn đặc trưng định lượng trực giao dừng $I(0)$ ($|r| \le 0{,}45$) và đối chứng hậu kiểm ba cấu hình đầu vào: \texttt{1F log\_return} (\texttt{input\_dim=1}), \texttt{4F} (\texttt{input\_dim=4}) và \texttt{Close gốc} chuẩn hóa \texttt{MinMaxScaler}. Kết quả cho thấy \texttt{1F log\_return} ổn định nhất qua các chân trời, trong khi \texttt{Close gốc} sụp đổ xuống $R^2 = -0{,}182$ ở $H = 7$ cho \texttt{LSTM} do dịch chuyển phân phối ngoài mẫu (\textit{Out-of-Distribution Shift}).

Kết quả thực đo trên 187 phiên Holdout Test khẳng định mô hình học sâu không thắng đồng đều ở mọi chân trời mà bộc lộ ưu thế theo độ dài dự báo. Tại bài toán đơn bước $H = 1$, \textbf{Linear Regression} đạt $R^2 = 0{,}928$ và $\text{RMSE} = 1.204{,}71\text{ VND}$; \textbf{ARIMA(5,1,0)} đạt $\text{MAE}$ thấp nhất ($854{,}10\text{ VND}$), còn \textbf{LSTM} dẫn đầu tỷ lệ dự báo đúng hướng (\textit{Directional Accuracy} -- DA $= 48{,}66\%$). Tại chân trời trung hạn $H = 5$, \textbf{ARIMA(5,1,0)} giữ vị trí tốt nhất về sai số giá ($\text{MAE} = 1.531{,}34\text{ VND}$, $R^2 = 0{,}755$), nhưng khi kéo dài lên $H = 7$, \textbf{LSTM} vươn lên dẫn đầu toàn diện về sai số mức giá ($\text{RMSE} = 2.393{,}25\text{ VND}$, $\text{MAE} = 1.707{,}14\text{ VND}$, $\text{MAPE} = 2{,}34\%$, $R^2 = 0{,}665$) và \textbf{1D-CNN} đạt DA cao nhất ($53{,}67\%$).

Ở chiều đánh giá chéo \textit{walk-forward}, chiến lược kế thừa trọng số \textbf{TH2 Warm Start} trên \textit{Fixed Rolling Window CV} (cửa sổ 600 phiên) giúp \textbf{LSTM} giảm Holdout MAE $11{,}5\%$ (từ $1.003{,}28$ xuống $887{,}94\text{ VND}$, $R^2 = 0{,}925$) và \textbf{1D-CNN} giảm $8{,}5\%$ (xuống $903{,}70\text{ VND}$, $R^2 = 0{,}924$). Đối chiếu chiến lược đa bước cho thấy ở $H = 5$, \textbf{LSTM Recursive} (cuốn chiếu 4 phiên cũ + 1 phiên dự báo) đạt $\text{MAE} = 1.527{,}14\text{ VND}$ và $\text{DA} = 57{,}16\%$; ngược lại ở $H = 7$, phương án \textbf{Direct Multi-Output} ổn định vượt trội, tránh hiện tượng bùng nổ sai số cộng dồn như trên \textbf{1D-CNN Recursive} ($\text{MAE}$ tăng vọt lên $2.532{,}85\text{ VND}$, $R^2 = 0{,}408$). Về tài nguyên thực thi trên CPU 20 luồng, \textbf{LSTM} chỉ tốn $0{,}255\text{ ms}$/truy vấn ($H = 7$) với tệp trọng số $55{,}90\text{ KB}$, nhanh hơn xấp xỉ $8{,}8\times$ và nhẹ hơn hơn $100\times$ so với \textbf{ARIMA(5,1,0)} ($2{,}236\text{ ms}$, $5.644{,}77\text{ KB}$), đáp ứng hoàn hảo yêu cầu phản hồi thời gian thực của ứng dụng Web Streamlit \texttt{app.py}.

% --- MUC LUC, TU VIET TAT, DANH MUC BANG VA HINH ---
\newpage
\tableofcontents

\newpage
\section*{DANH MỤC TỪ VIẾT TẮT}
\addcontentsline{toc}{section}{Danh Mục Từ Viết Tắt}
\begin{table}[H]
\centering
\caption{Danh mục các thuật ngữ và từ viết tắt sử dụng trong báo cáo.}
\label{tab:abbreviations}
\normalsize
\begin{tabularx}{\textwidth}{L{3.6cm}Y}
\toprule
\textbf{Từ viết tắt} & \textbf{Giải thích đầy đủ} \\
\midrule
ADF & Augmented Dickey--Fuller (Kiểm định nghiệm đơn vị / tính dừng chuỗi thời gian) \\
ARIMA & Autoregressive Integrated Moving Average (Mô hình tự hồi quy tích hợp trung bình trượt) \\
CNN (1D-CNN) & Convolutional Neural Network (Mạng nơ-ron tích chập một chiều) \\
CV & Cross-Validation (Kiểm định chéo chuỗi thời gian dạng Walk-Forward) \\
DA & Directional Accuracy (Tỷ lệ dự báo đúng chiều tăng/giảm của giá) \\
EDA & Exploratory Data Analysis (Phân tích khám phá dữ liệu) \\
HOSE & Ho Chi Minh City Stock Exchange (Sở Giao dịch Chứng khoán TP.HCM) \\
LSTM & Long Short-Term Memory (Mạng bộ nhớ dài--ngắn hạn) \\
MA20 & Moving Average 20 (Đường trung bình động giản đơn 20 phiên) \\
MAE & Mean Absolute Error (Sai số tuyệt đối trung bình, đơn vị VND) \\
MAPE & Mean Absolute Percentage Error (Phần trăm sai số tuyệt đối trung bình) \\
OHLCV & Open, High, Low, Close, Volume (Giá mở, cao, thấp, đóng cửa và khối lượng) \\
OLS & Ordinary Least Squares (Phương pháp bình phương tối thiểu thông thường) \\
OOD & Out-of-Distribution (Dịch chuyển phân phối dữ liệu ngoài miền huấn luyện) \\
PACF & Partial Autocorrelation Function (Hàm tự tương quan riêng phần) \\
RMSE & Root Mean Squared Error (Căn bậc hai sai số toàn phương trung bình, VND) \\
RSS & Resident Set Size (Bộ nhớ vật lý thực tế tiến trình chiếm dụng trên RAM) \\
TH1 / TH2 & Trường hợp 1: Cold Start (Khởi tạo mới) / Trường hợp 2: Warm Start (Kế thừa trọng số) \\
\bottomrule
\end{tabularx}
\end{table}

\newpage
\listoftables
\newpage
\listoffigures

% ==========================================
% 3. NOI DUNG CHINH (SO A RAP)
% ==========================================
\newpage
\pagenumbering{arabic}
\setcounter{page}{1}

% ------------------------------------------
% CHUONG 1: DAT VAN DE, KIEN TRUC & LO TRINH
% ------------------------------------------
\section{Đặt Vấn Đề, Kiến Trúc Hệ Thống và Lộ Trình Thực Thi}

\subsection{Bối cảnh bài toán: Từ thực tế thị trường đến đặc tả kỹ thuật}
Dự báo chuỗi thời gian tài chính trên thị trường chứng khoán Việt Nam đặt ra thách thức kép về cả bản chất thống kê lẫn kỹ thuật triển khai. Cổ phiếu Tổng Công ty Cổ phần Công trình Viettel (\texttt{CTR.VN}), niêm yết trên sàn HOSE với đơn vị yết giá là đồng Việt Nam (VND) và biên độ dao động trần/sàn $\pm 7\%$ mỗi phiên, thể hiện rõ tính phi tuyến và sự chuyển dịch chế độ thị trường theo chu kỳ. Trong giai đoạn từ 23/02/2022 đến 20/11/2026 (1.238 phiên giao dịch hợp lệ), giá đóng cửa \texttt{CTR.VN} trải qua pha tăng trưởng mạnh giai đoạn 2022--2024 (vượt ngưỡng $134.000\text{ VND}$) trước khi bước vào nhịp điều chỉnh kéo dài trong năm 2025--2026.

Từ góc độ ứng dụng phân tích định lượng (\textit{Business Context}), nhà đầu tư và chuyên viên phân tích cần một công cụ đối chiếu công bằng giữa các mô hình kinh tế lượng cổ điển và mạng học sâu trên cùng một mặt bằng dữ liệu thực tế, đồng thời theo dõi được cả sai số tuyệt đối bằng VND lẫn độ trễ phản hồi khi vận hành trực tuyến. Tuy nhiên, quá trình xây dựng hệ thống dự báo dễ vấp phải ba lỗi kỹ thuật nghiêm trọng: (i) xáo trộn trục thời gian hoặc khớp bộ chuẩn hóa trên toàn bộ tập dữ liệu gây rò rỉ thông tin tương lai (\textit{Data Leakage}); (ii) đưa trực tiếp bốn cột giá thô \texttt{Open, High, Low, Close} đa cộng tuyến nặng ($r \approx 1{,}00$) vào mạng nơ-ron; và (iii) chuẩn hóa \texttt{MinMaxScaler} trực tiếp trên chuỗi giá không dừng $I(1)$, khiến mô hình sụp đổ khi tập kiểm thử rơi ra ngoài miền giá huấn luyện (\textit{Out-of-Distribution Shift}).

Để giải quyết triệt để các điểm nghẽn này, đề tài thiết kế hệ thống \textbf{StockVision} nhằm trả lời ba câu hỏi nghiên cứu cốt lõi:
\begin{enumerate}
    \item \textbf{Hiệu năng theo chân trời dự báo ($H \in \{1, 5, 7\}$):} Với cửa sổ nhìn lại cố định $L = 5$ phiên giao dịch (trọn vẹn một tuần Thứ Hai -- Thứ Sáu trên HOSE), mạng \textbf{LSTM} và \textbf{1D-CNN} có vượt qua các mô hình nền \textbf{Linear Regression} và \textbf{ARIMA(5,1,0)} khi chuyển từ dự báo đơn bước ($H = 1$) sang đa bước ($H = 5, 7$) hay không?
    \item \textbf{Tác động của biểu diễn đầu vào và tính dừng:} Chuyển đổi chuỗi giá sang không gian tỷ suất sinh lời logarit dừng $I(0)$ (\texttt{1F log\_return}) khác biệt như thế nào so với việc đưa bộ bốn đặc trưng kỹ thuật (\texttt{4F}) hoặc giá đóng cửa thô (\texttt{Close gốc}) vào mạng học sâu?
    \item \textbf{Độ ổn định Walk-Forward, Chiến lược Đa bước và Tài nguyên:} Việc giữ cửa sổ trượt cố định (\textit{Rolling CV}) kết hợp kế thừa trọng số (\textit{Warm Start}) có giúp mạng học sâu thích nghi tốt hơn với pha đổi xu hướng so với khởi tạo lại (\textit{Cold Start}) không? Và giữa phương án dự báo thẳng (\textit{Direct}) với cuốn chiếu (\textit{Recursive}), lựa chọn nào cân bằng tối ưu giữa độ chính xác và độ trễ suy luận trên CPU?
\end{enumerate}

\subsection{Kiến trúc phần mềm 6 tầng và lộ trình thực thi chuẩn hóa}
Toàn bộ mã nguồn của \textbf{StockVision} được tổ chức theo kiến trúc phân lớp (\textit{Clean Architecture}) gồm sáu tầng độc lập với quy tắc phụ thuộc một chiều: \texttt{utils $\leftarrow$ datasets $\leftarrow$ models $\leftarrow$ training $\leftarrow$ predict}, trong khi tầng \texttt{evaluation} tách biệt hoàn toàn khỏi logic huấn luyện để bảo đảm tính khách quan khi chấm điểm. Tệp \texttt{config/default\_config.yaml} khóa chặt toàn bộ tham số thực nghiệm chuẩn (\texttt{ticker: CTR.VN}, \texttt{lookback: 5}, \texttt{epochs: 20}, \texttt{lr: 0.005}, \texttt{hidden\_dim: 32}, \texttt{dropout: 0.1}, \texttt{seed: 42}). Bảng \ref{tab:roadmap} tóm tắt lộ trình sáu giai đoạn khép kín và các mô-đun tương ứng.

\begin{table}[H]
\centering
\caption{Lộ trình thực thi sáu giai đoạn và phân bổ mô-đun trong hệ thống StockVision.}
\label{tab:roadmap}
\small
\begin{tabularx}{\textwidth}{C{0.9cm}L{2.8cm}Y L{4.6cm}}
\toprule
\textbf{Bước} & \textbf{Giai đoạn} & \textbf{Nhiệm vụ xử lý chính \& Ràng buộc} & \textbf{Mô-đun triển khai} \\
\midrule
1 & Nạp \& Kiểm tra dữ liệu & Đọc snapshot bất biến \texttt{CTR.VN.csv} (1.238 phiên), kiểm tra schema, kiểu số và ngày giao dịch HOSE. & \code{src/datasets/collection.py}; \code{validation.py} \\
2 & Khám phá (EDA) & Khảo sát phân phối, kiểm định tính dừng ADF, mùa vụ 5 phiên và PACF duy nhất trên tập Train. & \code{src/datasets/eda.py}; \code{notebooks/01\_eda.ipynb} \\
3 & Đặc trưng \& Cửa sổ & Kiểm toán đa cộng tuyến, rút gọn 4 biến $I(0)$, khóa ranh giới split và đóng gói cửa sổ $L = 5$. & \code{src/datasets/features.py}; \code{windows.py} \\
4 & Mô hình hóa & Huấn luyện 4 lớp mô hình (LR, ARIMA, LSTM, 1D-CNN) cho $H \in \{1, 5, 7\}$ với \texttt{HuberLoss}. & \code{src/models/}; \code{src/training/} \\
5 & Kiểm định \& Benchmark & Đánh giá Single-Split, Expanding/Rolling CV (TH1/TH2), Direct/Recursive, Ablation và CPU/RAM. & \code{src/evaluation/}; \code{scripts/} \\
6 & Công bố \& Phục vụ & Lưu trọng số thật vào \texttt{registry.json}, xuất CSV/PNG, báo cáo HTML/PDF và Web App Streamlit. & \code{outputs/published/}; \code{app.py} \\
\bottomrule
\end{tabularx}
\end{table}

% ------------------------------------------
% CHUONG 2: DU LIEU, EDA VA KY THUAT DAC TRUNG
% ------------------------------------------
\section{Dữ Liệu, Phân Tích Khám Phá và Kỹ Thuật Đặc Trưng}

\subsection{Chiến lược chia tập theo thời gian và kỷ luật chống rò rỉ}
Để mô phỏng trung thực điều kiện dự báo trong thực tế, tập dữ liệu 1.238 phiên của \texttt{CTR.VN} được khóa cứng theo đúng trình tự thời gian với tỷ lệ 70\% / 15\% / 15\% mà tuyệt đối không xáo trộn (\textit{no shuffle}). Tám trăm sáu mươi sáu (866) phiên đầu tiên dùng để huấn luyện mô hình và khớp toàn bộ tham số thống kê (\texttt{scaler}, \texttt{ARIMA}, \texttt{OLS}); 185 phiên tiếp theo làm tập kiểm định (\textit{Validation}) phục vụ theo dõi hội tụ và dò siêu tham số; 187 phiên cuối cùng bị niêm phong làm \textit{Holdout Test} để đánh giá năng lực tổng quát hóa ở giai đoạn tương lai (Bảng \ref{tab:splits} và Hình \ref{fig:split-timeline}). Các cửa sổ trượt đầu tiên của tập Validation và Holdout Test được phép sử dụng lịch sử giá liền trước ranh giới làm đầu vào, nhưng nhãn mục tiêu luôn nằm hoàn toàn trong vùng đánh giá tương ứng.

\begin{table}[H]
\centering
\caption{Phân chia theo trục thời gian của thí nghiệm Single-Split trên CTR.VN.}
\label{tab:splits}
\small
\begin{tabularx}{\textwidth}{L{2.5cm}C{1.8cm}L{4.2cm}Y}
\toprule
\textbf{Phân tập} & \textbf{Số phiên} & \textbf{Khoảng thời gian} & \textbf{Vai trò chống rò rỉ dữ liệu} \\
\midrule
Train (70\%) & 866 & 23/02/2022 -- 18/06/2025 & Fit trọng số mô hình và toàn bộ tham số chuẩn hóa. \\
Validation (15\%) & 185 & 19/06/2025 -- 04/03/2026 & Theo dõi loss hội tụ và dò siêu tham số sạch leakage. \\
Holdout Test (15\%) & 187 & 05/03/2026 -- 20/11/2026 & Đánh giá cuối cùng độc lập trên dữ liệu tương lai. \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_split_timeline.png}}
\caption{Phân vùng thời gian 1.238 phiên giao dịch CTR.VN theo tỷ lệ 70/15/15 không xáo trộn.}
\label{fig:split-timeline}
\end{figure}

\subsection{Phân tích khám phá dữ liệu (EDA) và kiểm định tính dừng trên tập Train}
Mọi thống kê mô tả và kiểm định giả thuyết đều được thực thi độc lập trên 866 phiên tập Train nhằm ngăn ngừa rò rỉ thông tin phân phối từ tương lai. Trong giai đoạn huấn luyện, giá đóng cửa \texttt{Close} dao động trong biên độ rất rộng từ $30.443{,}95\text{ VND}$ đến $134.021{,}55\text{ VND}$ (trung bình $74.905{,}08\text{ VND}$, độ lệch chuẩn $24.999{,}21\text{ VND}$), với hệ số nhọn (\textit{kurtosis}) âm ($-1{,}188$) phản ánh cấu trúc đa đỉnh theo các chế độ tăng/giảm giá. Ngược lại, chuỗi sai phân bậc nhất tập trung quanh giá trị trung bình $30{,}49\text{ VND}$ với độ lệch chuẩn $1.893{,}80\text{ VND}$ và độ nhọn dương ($3{,}228$), cho thấy sự xuất hiện của các phiên biến động mạnh hai đuôi (Bảng \ref{tab:eda-stats}).

\begin{table}[H]
\centering
\caption{Thống kê mô tả và kiểm định tính dừng ADF trên 866 phiên tập Train CTR.VN.}
\label{tab:eda-stats}
\small
\begin{tabularx}{\textwidth}{L{4.2cm}R{2.8cm}R{2.8cm}Y}
\toprule
\textbf{Chỉ số thống kê / Kiểm định} & \textbf{Close gốc ($I(1)$)} & \textbf{Sai phân bậc 1 ($I(0)$)} & \textbf{Diễn giải thống kê} \\
\midrule
Số quan sát ($n$) & 866 & 866 & Đủ mẫu kiểm định trên tập Train \\
Trung bình (VND) & 74.905,08 & 30,49 & Sai phân dao động quanh ngưỡng 0 \\
Độ lệch chuẩn (VND) & 24.999,21 & 1.893,80 & Độ phân tán biến động theo phiên \\
Nhỏ nhất / Lớn nhất (VND) & 30.443,95 / 134.021,55 & -- & Biên độ giá Train trải rộng 4,4 lần \\
Trung vị (Q25 -- Q75) & 68.206,89 (53.802--102.655) & -- & Phân bố lệch phải nhẹ (Skew $= 0{,}387$) \\
Kurtosis & $-1{,}188$ & $3{,}228$ & Chuỗi sai phân có đuôi dày (\textit{fat tails}) \\
ADF Statistic ($p$-value) & $-1{,}252$ ($p = 0{,}6510$) & $-27{,}497$ ($p < 0{,}0001$) & Giá gốc không dừng; sai phân dừng mạnh \\
\bottomrule
\end{tabularx}
\end{table}

Quan sát trực quan Hình \ref{fig:eda-price-logreturn} cho thấy đường giá đóng cửa \texttt{CTR.VN} (màu đen) bám sát đường trung bình động \texttt{MA20} (nét đứt đỏ) trong suốt pha tăng 2023--2024 và pha điều chỉnh 2025--2026. Ở khung dưới, chuỗi tỷ suất sinh lời logarit $r_t = \ln(P_t / P_{t-1})$ (màu xanh dương) dao động ổn định quanh trục $0{,}00$ với độ lệch chuẩn $\sigma = 0{,}0236$, bị chặn trên/dưới bởi biên độ trần/sàn $\pm 7\%$ của sàn HOSE (hai đường chấm đỏ). Kết quả kiểm định Augmented Dickey-Fuller xác nhận giá gốc có thống kê $-1{,}252$ ($p = 0{,}6510 > 0{,}05$), không thể bác bỏ giả thuyết nghiệm đơn vị; trong khi sai phân bậc nhất đạt $-27{,}497$ ($p < 0{,}0001$), chứng minh tính dừng mạnh $I(0)$.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_eda_price_ma20_logreturn.png}}
\caption{Diễn biến giá đóng cửa CTR.VN, đường MA20, phân vùng 70/15/15 và chuỗi Log-Return dừng $I(0)$ bị chặn bởi biên độ HOSE $\pm 7\%$.}
\label{fig:eda-price-logreturn}
\end{figure}

Để thiết lập cơ sở khoa học cho độ dài cửa sổ nhìn lại $L = 5$, Hình \ref{fig:eda-seasonal-pacf} trình bày kết quả phân rã thành phần mùa vụ chu kỳ 5 phiên (120 phiên Train cuối) kết hợp đồ thị tự tương quan riêng phần (PACF) của chuỗi \texttt{log\_return}. Thành phần mùa vụ lặp lại nhịp điệu tuần giao dịch 5 ngày với biên độ khoảng $-240$ đến $+190\text{ VND}$. Quan trọng hơn, biểu đồ PACF cho thấy các cột tương quan chỉ nhô đáng kể quanh độ trễ ngắn (\textit{Lag 1}) và nhanh chóng nằm gọn trong vùng tin cậy 95\% (dải xám) khi vượt qua ngưỡng $L = 5$ (đường đứt đỏ). Do đó, việc cố định $L = 5$ vừa bảo toàn thông tin xung lượng tuần giao dịch gần nhất, vừa tránh nạp nhiễu từ các độ trễ xa không mang tín hiệu dự báo tuyến tính.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_eda_seasonal_pacf.png}}
\caption{Thành phần mùa vụ chu kỳ tuần 5 phiên (trên) và đồ thị tự tương quan riêng phần PACF của Log-Return (dưới) củng cố lựa chọn $L = 5$.}
\label{fig:eda-seasonal-pacf}
\end{figure}

Bên cạnh kiểm định dừng và PACF, hệ thống khảo sát thêm phân phối biến động lăn và phân rã chuỗi trên tập Train (Hình \ref{fig:eda-volatility} và Hình \ref{fig:eda-decomposition}). Độ biến động lăn 20 phiên và 60 phiên không giữ nguyên hằng số mà phình to rõ rệt vào các nhịp đảo chiều mạnh giữa năm 2022 và đầu năm 2024, lý giải vì sao báo cáo cần đánh giá mô hình qua nhiều \textit{fold} thời gian thay vì chỉ nhìn một con số tổng hợp.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_rolling_volatility.png}}
\caption{Biến động lăn theo cửa sổ 20 phiên và 60 phiên trên tập Train cho thấy hiện tượng tụ cụm biến động (\textit{volatility clustering}).}
\label{fig:eda-volatility}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_decomposition.png}}
\caption{Phân rã chuỗi giá đóng cửa tập Train thành thành phần xu hướng, mùa vụ 5 phiên và phần dư.}
\label{fig:eda-decomposition}
\end{figure}

\subsection{Kiểm toán đa cộng tuyến, rút gọn đặc trưng và hợp đồng Tensor}
Một sai lầm phổ biến trong dự báo chứng khoán bằng học sâu là đưa nguyên năm cột \texttt{OHLCV} thô vào mạng. Ma trận tương quan hợp nhất $9 \times 9$ trên Hình \ref{fig:corr-heatmap} phơi bày mức độ đa cộng tuyến gần như tuyệt đối ở góc trên bên trái: bốn biến giá \texttt{Open}, \texttt{High}, \texttt{Low}, \texttt{Close} có hệ số tương quan cặp đạt $1{,}00$ ($r \approx 0{,}997$--$0{,}999$). Sau khi loại bỏ các biến kỹ thuật dư thừa ở giai đoạn trước (\texttt{intraday\_body} có $r \approx 0{,}83$--$0{,}85$ với \texttt{log\_return}; \texttt{rsi\_14\_norm} có $r \approx 0{,}86$ với \texttt{trend\_dist\_ma20}), mô-đun \texttt{src/datasets/features.py} giữ lại đúng bốn đặc trưng định lượng dừng $I(0)$ có tính trực giao cao ($|r| \le 0{,}45$), được định nghĩa trong Bảng \ref{tab:features} và trực quan hóa động thái qua Hình \ref{fig:feat-dynamics}.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.94\textwidth]{ctr_ohlcv_correlation_heatmap.png}}
\caption{Ma trận tương quan chung 9$\times$9 giữa OHLCV thô (đa cộng tuyến $\approx 1{,}00$) và 4 đặc trưng rút gọn $I(0)$ ($|r| \le 0{,}45$).}
\label{fig:corr-heatmap}
\end{figure}

\begin{table}[H]
\centering
\caption{Định nghĩa toán học và ý nghĩa định lượng của bộ 4 đặc trưng rút gọn dừng $I(0)$.}
\label{tab:features}
\small
\begin{tabularx}{\textwidth}{L{3.2cm}L{6.2cm}Y}
\toprule
\textbf{Đặc trưng} & \textbf{Công thức định nghĩa} & \textbf{Ý nghĩa tài chính \& thống kê} \\
\midrule
\texttt{log\_return} & $r_t = \ln(\text{Close}_t / \text{Close}_{t-1})$ & Tỷ suất sinh lời liên tục theo phiên; dừng $I(0)$ và đối xứng. \\
\texttt{intraday\_spread} & $(\text{High}_t - \text{Low}_t) / \text{Close}_t$ & Biên độ dao động nội phiên chuẩn hóa theo mức giá. \\
\texttt{volume\_ratio} & $\ln(\text{Volume}_t / \text{MA}_{20}(\text{Volume}_t))$ & Đột biến thanh khoản tương đối so với nền 20 phiên. \\
\texttt{trend\_dist\_ma20} & $(\text{Close}_t - \text{MA}_{20}(\text{Close}_t)) / \text{MA}_{20}(\text{Close}_t)$ & Độ lệch chuẩn hóa của giá so với xu hướng ngắn hạn. \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_feat_dynamics_4metrics.png}}
\caption{Diễn biến theo thời gian của 4 đặc trưng dừng $I(0)$ trên tập dữ liệu CTR.VN.}
\label{fig:feat-dynamics}
\end{figure}

Từ cửa sổ nhìn lại cố định $L = 5$ giá đóng cửa liên tiếp $[P_{t-4}, P_{t-3}, P_{t-2}, P_{t-1}, P_t]$, hợp đồng tensor đầu vào/đầu ra được quy chuẩn hóa như minh họa tại Hình \ref{fig:window-diagram}:
\begin{itemize}[leftmargin=1.2cm]
    \item \textbf{Linear Regression:} Nhận trực tiếp vector 5 mức giá chuẩn hóa dạng $(B, 5)$, dự báo thẳng vector $H$ bước $(B, H)$.
    \item \textbf{ARIMA(5,1,0):} Nhận chuỗi 1D giá đóng cửa \texttt{Close}, thực hiện sai phân bậc 1 nội tại và dự báo qua bộ lọc Kalman.
    \item \textbf{LSTM \& 1D-CNN (Nhánh chính thức \texttt{1F log\_return}):} Từ 5 mức giá gần nhất trích ra đúng 4 bước tỷ suất sinh lời liên tiếp $[r_{t-3}, r_{t-2}, r_{t-1}, r_t]$, đóng gói thành tensor $(B, 4, 1)$. Mạng dự báo tích lũy log-return $\hat{r}_{t+h}$ với $h \in \{1 \dots H\}$ và khôi phục giá VND nhân quả hoàn toàn bằng công thức:
    \begin{equation}
        \hat{P}_{t+h} = P_t \cdot \exp(\hat{r}_{t+h})
    \end{equation}
\end{itemize}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_sliding_window_diagram.png}}
\caption{Sơ đồ ánh xạ cửa sổ trượt cố định $L = 5$ sang các chân trời dự báo $H \in \{1, 5, 7\}$.}
\label{fig:window-diagram}
\end{figure}

% ------------------------------------------
% CHUONG 3: CO SO LY THUYET & GIAO THUC HUAN LUYEN
% ------------------------------------------
\section{Mô Hình Hóa và Thực Nghiệm Đơn Bước ($H = 1$)}

\subsection{Bốn lớp mô hình đối đầu và hàm mục tiêu}
Hệ thống đặt bốn mô hình đại diện cho hai trường phái (kinh tế lượng/tuyến tính và học sâu) trên cùng một dữ liệu và thước đo VND:
\begin{enumerate}
    \item \textbf{Linear Regression (OLS):} Mô hình tuyến tính đa đầu ra giải nghiệm đóng $\hat{\mathbf{W}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{Y}$ trên 5 giá trị trễ, đóng vai trò mốc cơ sở nhanh và ổn định phương sai.
    \item \textbf{ARIMA(5,1,0):} Mô hình tự hồi quy bậc $p = 5$ kết hợp sai phân bậc $d = 1$ khớp bằng ước lượng hợp lý cực đại (MLE) trên Train. Trên Holdout Test, mô hình sử dụng cơ chế nhân quả \texttt{append(refit=False)} để cập nhật trạng thái Kalman theo từng phiên mới mà không tái ước lượng tham số tương lai.
    \item \textbf{LSTMForecaster:} Mạng hồi quy 2 tầng ẩn (\texttt{hidden\_dim=32}, \texttt{dropout=0.1}) xử lý tuần tự tensor $(B, 4, 1)$, đọc trạng thái ẩn bước cuối qua tầng tuyến tính \texttt{Linear(32, H)}. Tại mỗi bước thời gian $t$, khối LSTM điều tiết dòng thông tin qua ba cổng và trạng thái ô nhớ:
    \begin{align}
        f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f), \quad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i), \\
        c_t &= f_t \odot c_{t-1} + i_t \odot \tanh(W_c [h_{t-1}, x_t] + b_c), \\
        o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o), \quad h_t = o_t \odot \tanh(c_t).
    \end{align}
    \item \textbf{CNN1DForecaster:} Mạng tích chập một chiều chuyển vị đầu vào sang $(B, 1, 4)$, đi qua hai khối trích xuất đặc trưng cục bộ: \texttt{Conv1d(1, 32, k=3, pad=1) $\rightarrow$ BatchNorm1d $\rightarrow$ ReLU $\rightarrow$ MaxPool1d(2)} và \texttt{Conv1d(32, 16, k=3, pad=1) $\rightarrow$ BatchNorm1d $\rightarrow$ ReLU}, sau đó gộp toàn cục \texttt{AdaptiveAvgPool1d(1)}, \texttt{Dropout(0.1)} và chiếu tuyến tính \texttt{Linear(16, H)}.
\end{enumerate}

Để hạn chế tác động cực đoan từ các phiên tăng/giảm kịch biên $\pm 7\%$ trên sàn HOSE, cả hai mạng học sâu đều tối ưu hàm mất mát \textbf{HuberLoss} ($\delta = 1{,}0$) kết hợp bộ tối ưu \textbf{Adam} (\texttt{lr=0.005}, \texttt{epochs=20}, \texttt{batch\_size=32}):
\begin{equation}
    \mathcal{L}_\delta(y, \hat{y}) =
    \begin{cases}
        \frac{1}{2}(y - \hat{y})^2, & \text{nếu } |y - \hat{y}| \le \delta \\
        \delta \left(|y - \hat{y}| - \frac{1}{2}\delta\right), & \text{ngược lại.}
    \end{cases}
\end{equation}

Chất lượng dự báo sau khi khôi phục về VND được đánh giá bằng năm thước đo chuẩn: \textbf{RMSE}, \textbf{MAE}, \textbf{MAPE (\%)}, hệ số xác định \textbf{$R^2$}, và tỷ lệ dự báo đúng chiều biến động giá \textbf{Directional Accuracy (DA)}:
\begin{align}
    \text{RMSE} &= \sqrt{\frac{1}{N}\sum_{i=1}^N (P_i - \hat{P}_i)^2}, \qquad
    \text{MAE} = \frac{1}{N}\sum_{i=1}^N |P_i - \hat{P}_i|, \\
    \text{DA} &= \frac{100\%}{N}\sum_{i=1}^N \mathbb{I}\!\left[\operatorname{sign}(P_{t+h} - P_t) = \operatorname{sign}(\hat{P}_{t+h} - P_t)\right].
\end{align}

\subsection{Thực nghiệm đơn bước ($H = 1$) trên Holdout Test}
Bảng \ref{tab:h1-results} tổng hợp hiệu năng thực đo của bốn mô hình trên 187 phiên Holdout Test (05/03/2026 -- 20/11/2026) cho bài toán dự báo giá đóng cửa ngày kế tiếp. Kết quả chỉ ra một thực tế quan trọng: ở chân trời ngắn nhất $H = 1$, các mô hình tuyến tính/thống kê vẫn rất khó bị đánh bại về sai số điểm. \textbf{Linear Regression} đạt $\text{RMSE} = 1.204{,}71\text{ VND}$ và $R^2 = 0{,}928$ tốt nhất bảng; \textbf{ARIMA(5,1,0)} đạt $\text{MAE}$ thấp nhất ($854{,}10\text{ VND}$, $\text{MAPE} = 1{,}18\%$). Trong khi đó, \textbf{LSTM} bám rất sát về mức giá ($R^2 = 0{,}926$) và dẫn đầu rõ rệt về khả năng bắt đúng chiều tăng/giảm (\textbf{DA $= 48{,}66\%$}), còn \textbf{1D-CNN} có xu hướng làm mượt quá mức nên đạt DA thấp nhất ($34{,}22\%$).

\begin{table}[H]
\centering
\caption{Kết quả thực nghiệm đơn bước ($H = 1$, $L = 5$) trên 187 phiên Holdout Test.}
\label{tab:h1-results}
\small
\begin{tabularx}{\textwidth}{Y C{2.2cm} C{2.0cm} C{1.6cm} C{1.6cm} C{2.2cm}}
\toprule
\textbf{Mô hình} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{MAPE (\%)} & \textbf{$R^2$ Score} & \textbf{DA (\%)} \\
\midrule
Linear Regression & \textbf{1.204,71} & 855,73 & 1,18\% & \textbf{0,928} & 41,71\% \\
ARIMA(5,1,0) & 1.212,08 & \textbf{854,10} & \textbf{1,18\%} & 0,927 & 40,64\% \\
LSTM & 1.220,12 & 880,15 & 1,21\% & 0,926 & \textbf{48,66\%} \\
1D-CNN & 1.270,22 & 945,42 & 1,31\% & 0,920 & 34,22\% \\
\bottomrule
\end{tabularx}
\end{table}

Quan sát trực quan trên 80 phiên cuối của tập Holdout Test (Hình \ref{fig:h1-traj}) cho thấy cả bốn đường dự báo đều bám sát nhịp giảm giá của \texttt{CTR.VN} từ vùng $77.000\text{ VND}$ xuống dưới $58.000\text{ VND}$. Tuy nhiên, đồ thị phân tán và phân phối phần dư (Hình \ref{fig:h1-scatter} và Hình \ref{fig:h1-residual}) nhắc nhở rằng hệ số $R^2 > 0{,}92$ phần lớn bắt nguồn từ tính liên tục của mức giá cổ phiếu theo ngày; phần dư $e = y - \hat{y}$ vẫn xuất hiện các điểm ngoại lai ở hai đuôi ứng với những phiên biến động mạnh gần biên độ $\pm 7\%$.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_single_step_trajectories.png}}
\caption{Quỹ đạo dự báo đơn bước $H = 1$ trên 80 phiên cuối của tập Holdout Test.}
\label{fig:h1-traj}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_scatter_actual_vs_predicted.png}}
\caption{Biểu đồ phân tán giữa giá thực tế và giá dự báo tại chân trời $H = 1$.}
\label{fig:h1-scatter}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_residual_distribution.png}}
\caption{Phân phối phần dư $e = y - \hat{y}$ của bốn mô hình tại $H = 1$.}
\label{fig:h1-residual}
\end{figure}

\subsection{Hai giao thức Walk-Forward CV và chiến lược học TH1 / TH2}
Ngoài phép chia đơn \textit{Single-Split} 70/15/15, hệ thống triển khai hai giao thức kiểm định chéo \textit{walk-forward} trên vùng phát triển ($n_{\text{dev}} = 1.051$ phiên) trước khi chấm trên cùng tập \textit{Holdout Test} $[1051..1238]$ (Bảng \ref{tab:cv-design}, Hình \ref{fig:cv-expanding} và Hình \ref{fig:cv-rolling}):
\begin{itemize}[leftmargin=1.2cm]
    \item \textbf{Expanding Window CV (Nhánh \texttt{main}):} Tập Train mở rộng tích lũy từ đầu chuỗi ($0 \rightarrow 600$, $0 \rightarrow 750$, $0 \rightarrow 900$, $0 \rightarrow 1051$) nhằm tận dụng tối đa lịch sử dài hạn.
    \item \textbf{Fixed Rolling Window CV (Nhánh \texttt{rolling}):} Giữ độ dài Train cố định đúng 600 phiên gần nhất ($0 \rightarrow 600$, $150 \rightarrow 750$, $300 \rightarrow 900$, $451 \rightarrow 1051$) để kiểm tra xem việc loại bỏ dữ liệu cũ năm 2022 có giúp mô hình thích nghi nhanh hơn với chế độ thị trường 2025--2026 hay không.
    \item \textbf{TH1 (Cold Start) so với TH2 (Warm Start):} Ở TH1, mô hình khởi tạo mới từ đầu tại từng fold (\texttt{seed=42}, \texttt{epochs=20}, \texttt{lr=0.005}). Ở TH2 (chỉ áp dụng cho LSTM và 1D-CNN), Fold 1 khởi tạo mới (\texttt{seed=101}, \texttt{epochs=20}, \texttt{lr=0.004}); từ Fold 2 đến Holdout Test, mạng nạp lại trọng số \texttt{state\_dict} từ fold liền trước và tinh chỉnh tiếp với \texttt{warm\_epochs=12}, \texttt{warm\_lr=0.002}.
\end{itemize}

\begin{table}[H]
\centering
\caption{Thiết kế ranh giới các fold trong Expanding Window CV và Fixed Rolling Window CV.}
\label{tab:cv-design}
\small
\begin{tabularx}{\textwidth}{L{2.8cm}C{2.0cm}C{2.4cm}C{2.4cm}Y}
\toprule
\textbf{Giao thức CV} & \textbf{Giai đoạn} & \textbf{Chỉ số Train} & \textbf{Chỉ số Đánh giá} & \textbf{Đặc điểm cơ chế} \\
\midrule
Expanding (\texttt{main}) & Fold 1 & $0 \rightarrow 600$ & $600 \rightarrow 750$ & Tập Train tăng dần kích thước \\
Expanding (\texttt{main}) & Fold 2 & $0 \rightarrow 750$ & $750 \rightarrow 900$ & Giữ toàn bộ dữ liệu quá khứ \\
Expanding (\texttt{main}) & Fold 3 & $0 \rightarrow 900$ & $900 \rightarrow 1051$ & Mốc đo Learning Curves \\
Expanding (\texttt{main}) & Holdout & $0 \rightarrow 1051$ & $1051 \rightarrow 1238$ & Huấn luyện trên toàn bộ vùng Dev \\
\midrule
Rolling (\texttt{rolling}) & Fold 1 & $0 \rightarrow 600$ & $600 \rightarrow 750$ & Cửa sổ Train cố định 600 phiên \\
Rolling (\texttt{rolling}) & Fold 2 & $150 \rightarrow 750$ & $750 \rightarrow 900$ & Trượt bỏ 150 phiên xa nhất \\
Rolling (\texttt{rolling}) & Fold 3 & $300 \rightarrow 900$ & $900 \rightarrow 1051$ & Mốc đo Learning Curves \\
Rolling (\texttt{rolling}) & Holdout & $451 \rightarrow 1051$ & $1051 \rightarrow 1238$ & Chỉ dùng 600 phiên gần nhất \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{expanding_folds_timeline.png}}
\caption{Sơ đồ phân chia các fold của giao thức Expanding Window CV (nhánh \texttt{main}).}
\label{fig:cv-expanding}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{rolling_folds_ziczac_timeline.png}}
\caption{Sơ đồ trượt cửa sổ cố định 600 phiên của giao thức Fixed Rolling Window CV (nhánh \texttt{rolling}).}
\label{fig:cv-rolling}
\end{figure}

\subsection{Hội tụ Learning Curves đơn bước ($H = 1$)}
Theo dõi đường cong học tập (\textit{Learning Curves}) tại Fold 3 (Validation $900..1051$) trong 20 epoch với hàm \texttt{HuberLoss} cho thấy cả hai kiến trúc đều hội tụ ổn định và không xuất hiện hiện tượng quá khớp (\textit{overfitting}). Tại $H = 1$ (Hình \ref{fig:h1-curves}), trên nhánh Expanding, \textbf{LSTM} đạt \texttt{Best Val = 0,000226} tại Epoch 16 và \textbf{1D-CNN} đạt \texttt{0,000220} tại Epoch 17; trên nhánh Rolling, đường mất mát của \textbf{LSTM} phẳng sớm hơn (\texttt{Best Val = 0,000227} tại Epoch 13), còn \textbf{1D-CNN} giảm dốc từ $0{,}033191$ xuống $0{,}000429$ (\texttt{Best Val = 0,000232} tại Epoch 18). 
\subsection{Đối chiếu Walk-Forward CV: Expanding so với Rolling và TH1 so với TH2}
Để kiểm chứng độ nhạy của mô hình trước sự dịch chuyển chế độ thị trường, Bảng \ref{tab:cv-holdout-h1} trình bày kết quả Holdout Test sau khi đi qua ba fold huấn luyện của hai nhánh \texttt{Expanding} và \texttt{Rolling}. Phát hiện nổi bật nhất nằm ở tác động của chiến lược kế thừa trọng số \textbf{TH2 Warm Start} trên nhánh \textbf{Fixed Rolling CV} (cửa sổ 600 phiên gần nhất):
\begin{itemize}[leftmargin=1.2cm]
    \item Với \textbf{LSTM}, TH2 trên Rolling CV giúp giảm Holdout MAE từ $1.003{,}28\text{ VND}$ xuống còn $887{,}94\text{ VND}$ (cải thiện $-11{,}5\%$) và nâng $R^2$ từ $0{,}914$ lên $0{,}925$. Trên Expanding CV, TH2 cũng giảm MAE từ $1.042{,}07$ xuống $926{,}99\text{ VND}$.
    \item Với \textbf{1D-CNN}, TH2 trên Rolling CV giảm Holdout MAE từ $987{,}34\text{ VND}$ xuống $903{,}70\text{ VND}$ (cải thiện $-8{,}5\%$, $R^2$ tăng lên $0{,}924$).
    \item Tuy nhiên, TH2 không làm tăng đồng đều \textit{Directional Accuracy} (DA giữ quanh $35{,}29\%$--$37{,}43\%$) và hiệu ứng cải thiện trên nhánh Expanding không đồng nhất cho \texttt{1D-CNN} (MAE tăng nhẹ từ $894{,}05$ lên $916{,}31\text{ VND}$).
\end{itemize}

\begin{table}[H]
\centering
\caption{Kết quả Holdout Test ($H = 1$) theo nhánh Walk-Forward CV và chiến lược học TH1 / TH2.}
\label{tab:cv-holdout-h1}
\small
\begin{tabularx}{\textwidth}{L{2.8cm}L{2.6cm}Y R{1.8cm} R{1.8cm} C{1.3cm} C{1.5cm}}
\toprule
\textbf{Nhánh CV} & \textbf{Chiến lược} & \textbf{Mô hình} & \chdr{RMSE\\(VND)} & \chdr{MAE\\(VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
Expanding (\texttt{main}) & TH1 Cold Start & Linear Regression & \textbf{1.204,08} & \textbf{855,31} & \textbf{0,928} & 38,50\% \\
Expanding (\texttt{main}) & TH1 Cold Start & ARIMA(5,1,0) & 1.212,87 & 855,72 & 0,927 & \textbf{41,71\%} \\
Expanding (\texttt{main}) & TH1 Cold Start & LSTM & 1.345,40 & 1.042,07 & 0,910 & 37,43\% \\
Expanding (\texttt{main}) & TH2 Warm Start & LSTM & 1.251,53 & 926,99 & 0,922 & 36,90\% \\
Expanding (\texttt{main}) & TH1 Cold Start & 1D-CNN & 1.241,65 & 894,05 & 0,923 & 40,64\% \\
Expanding (\texttt{main}) & TH2 Warm Start & 1D-CNN & 1.241,68 & 916,31 & 0,923 & 36,90\% \\
\midrule
Rolling (\texttt{rolling}) & TH1 Cold Start & Linear Regression & 1.235,78 & 903,82 & 0,924 & 37,43\% \\
Rolling (\texttt{rolling}) & TH1 Cold Start & ARIMA(5,1,0) & \textbf{1.214,43} & \textbf{858,00} & \textbf{0,927} & \textbf{43,32\%} \\
Rolling (\texttt{rolling}) & TH1 Cold Start & LSTM & 1.314,12 & 1.003,28 & 0,914 & 37,43\% \\
Rolling (\texttt{rolling}) & TH2 Warm Start & LSTM & 1.231,40 & 887,94 & 0,925 & 37,43\% \\
Rolling (\texttt{rolling}) & TH1 Cold Start & 1D-CNN & 1.338,91 & 987,34 & 0,911 & 37,97\% \\
Rolling (\texttt{rolling}) & TH2 Warm Start & 1D-CNN & 1.238,41 & 903,70 & 0,924 & 35,29\% \\
\bottomrule
\end{tabularx}
\end{table}

Ma trận nhiệt $R^2$ qua bốn giai đoạn (Fold 1, Fold 2, Fold 3, Holdout) trên Hình \ref{fig:h1-heatmap} và đối chiếu cột trên Rolling CV (Hình \ref{fig:rolling-th1-th2}) cho thấy sự biến thiên mạnh giữa các thời kỳ: tại Fold 2 (giai đoạn xu hướng rõ), cả bốn mô hình đều đạt $R^2 \approx 0{,}976$--$0{,}977$, nhưng tại Fold 3 (vùng chuyển pha 900--1051), $R^2$ lùi về $0{,}861$--$0{,}874$. Quỹ đạo dự báo trên Rolling CV (Hình \ref{fig:rolling-traj}) xác nhận khả năng bám sát pha giảm cuối năm 2026 của bộ mô hình sau khi loại bỏ dữ liệu cũ năm 2022.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_cv_heatmap_summary.png}}
\caption{Ma trận nhiệt $R^2$ qua 3 Fold và Holdout Test của Expanding Window CV (TH1 Cold Start so với TH2 Warm Start).}
\label{fig:h1-heatmap}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{rolling_cv_th1_vs_th2_comparison.png}}
\caption{So sánh hiệu năng $R^2$ và MAE giữa TH1 Cold Start và TH2 Warm Start trên Fixed Rolling CV.}
\label{fig:rolling-th1-th2}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{rolling_cv_holdout_trajectories.png}}
\caption{Quỹ đạo dự báo 80 phiên Holdout cuối trên nhánh Fixed Rolling CV.}
\label{fig:rolling-traj}
\end{figure}

Để cung cấp cái nhìn đầy đủ qua từng giai đoạn từ Fold 1 đến Holdout Test, Bảng \ref{tab:appendix-h1-expanding} và Bảng \ref{tab:appendix-h1-rolling} trình bày trọn vẹn số liệu đo được trên hai nhánh giao thức.

\begingroup
\footnotesize
\begin{longtable}{L{2.6cm}L{1.9cm}L{2.9cm}R{1.8cm}R{1.8cm}C{1.2cm}C{1.3cm}}
\caption{Kết quả chi tiết Walk-Forward CV tại $H = 1$ trên nhánh Expanding (\texttt{main}).}\label{tab:appendix-h1-expanding}\\
\toprule
\textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endfirsthead
\caption[]{Kết quả chi tiết Walk-Forward CV tại $H = 1$ trên nhánh Expanding (tiếp theo).}\\
\toprule
\textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endhead
\bottomrule
\endfoot
TH1: Cold Start & Fold 1 & Linear Regression & 2.553,91 & 1.750,48 & 0,890 & 47,33\% \\
TH1: Cold Start & Fold 1 & ARIMA(5,1,0) & 2.540,82 & 1.725,83 & 0,891 & 46,67\% \\
TH1: Cold Start & Fold 1 & LSTM & 2.542,15 & 1.729,33 & 0,891 & 45,33\% \\
TH1: Cold Start & Fold 1 & 1D-CNN & 2.569,09 & 1.727,40 & 0,889 & 48,00\% \\
TH2: Warm Start & Fold 1 & LSTM & 2.538,41 & 1.722,12 & 0,891 & 42,67\% \\
TH2: Warm Start & Fold 1 & 1D-CNN & 2.537,78 & 1.708,38 & 0,891 & 50,00\% \\
\midrule
TH1: Cold Start & Fold 2 & Linear Regression & 1.998,93 & 1.371,33 & 0,977 & 32,00\% \\
TH1: Cold Start & Fold 2 & ARIMA(5,1,0) & 2.007,01 & 1.359,47 & 0,977 & 34,00\% \\
TH1: Cold Start & Fold 2 & LSTM & 2.037,04 & 1.422,68 & 0,976 & 31,33\% \\
TH1: Cold Start & Fold 2 & 1D-CNN & 2.003,41 & 1.382,65 & 0,977 & 39,33\% \\
TH2: Warm Start & Fold 2 & LSTM & 1.985,93 & 1.346,72 & 0,977 & 47,33\% \\
TH2: Warm Start & Fold 2 & 1D-CNN & 2.048,36 & 1.408,82 & 0,976 & 45,33\% \\
\midrule
TH1: Cold Start & Fold 3 & Linear Regression & 1.703,96 & 1.149,21 & 0,874 & 43,71\% \\
TH1: Cold Start & Fold 3 & ARIMA(5,1,0) & 1.703,06 & 1.135,63 & 0,874 & 38,41\% \\
TH1: Cold Start & Fold 3 & LSTM & 1.724,32 & 1.170,93 & 0,871 & 43,71\% \\
TH1: Cold Start & Fold 3 & 1D-CNN & 1.788,93 & 1.248,54 & 0,861 & 37,75\% \\
TH2: Warm Start & Fold 3 & LSTM & 1.739,00 & 1.185,29 & 0,868 & 43,71\% \\
TH2: Warm Start & Fold 3 & 1D-CNN & 1.717,29 & 1.172,84 & 0,872 & 44,37\% \\
\midrule
TH1: Cold Start & Holdout Test & Linear Regression & 1.204,08 & 855,31 & 0,928 & 38,50\% \\
TH1: Cold Start & Holdout Test & ARIMA(5,1,0) & 1.212,87 & 855,72 & 0,927 & 41,71\% \\
TH1: Cold Start & Holdout Test & LSTM & 1.345,40 & 1.042,07 & 0,910 & 37,43\% \\
TH1: Cold Start & Holdout Test & 1D-CNN & 1.241,65 & 894,05 & 0,923 & 40,64\% \\
TH2: Warm Start & Holdout Test & LSTM & 1.251,53 & 926,99 & 0,922 & 36,90\% \\
TH2: Warm Start & Holdout Test & 1D-CNN & 1.241,68 & 916,31 & 0,923 & 36,90\% \\
\end{longtable}
\endgroup

\begingroup
\footnotesize
\begin{longtable}{L{2.6cm}L{1.9cm}L{2.9cm}R{1.8cm}R{1.8cm}C{1.2cm}C{1.3cm}}
\caption{Kết quả chi tiết Walk-Forward CV tại $H = 1$ trên nhánh Rolling (\texttt{rolling}).}\label{tab:appendix-h1-rolling}\\
\toprule
\textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endfirsthead
\caption[]{Kết quả chi tiết Walk-Forward CV tại $H = 1$ trên nhánh Rolling (tiếp theo).}\\
\toprule
\textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endhead
\bottomrule
\endfoot
TH1: Cold Start & Fold 1 & Linear Regression & 2.553,91 & 1.750,48 & 0,890 & 47,33\% \\
TH1: Cold Start & Fold 1 & ARIMA(5,1,0) & 2.540,82 & 1.725,83 & 0,891 & 46,67\% \\
TH1: Cold Start & Fold 1 & LSTM & 2.537,04 & 1.715,25 & 0,891 & 46,67\% \\
TH1: Cold Start & Fold 1 & 1D-CNN & 2.569,09 & 1.727,40 & 0,889 & 48,00\% \\
TH2: Warm Start & Fold 1 & LSTM & 2.538,41 & 1.722,12 & 0,891 & 42,67\% \\
TH2: Warm Start & Fold 1 & 1D-CNN & 2.537,78 & 1.708,38 & 0,891 & 50,00\% \\
\midrule
TH1: Cold Start & Fold 2 & Linear Regression & 2.001,92 & 1.373,70 & 0,977 & 30,00\% \\
TH1: Cold Start & Fold 2 & ARIMA(5,1,0) & 2.015,06 & 1.369,75 & 0,977 & 36,00\% \\
TH1: Cold Start & Fold 2 & LSTM & 2.005,34 & 1.425,78 & 0,977 & 47,33\% \\
TH1: Cold Start & Fold 2 & 1D-CNN & 2.040,32 & 1.420,48 & 0,976 & 42,00\% \\
TH2: Warm Start & Fold 2 & LSTM & 2.035,16 & 1.418,78 & 0,976 & 32,00\% \\
TH2: Warm Start & Fold 2 & 1D-CNN & 2.011,90 & 1.399,16 & 0,977 & 39,33\% \\
\midrule
TH1: Cold Start & Fold 3 & Linear Regression & 1.700,60 & 1.148,41 & 0,874 & 40,40\% \\
TH1: Cold Start & Fold 3 & ARIMA(5,1,0) & 1.706,37 & 1.137,83 & 0,873 & 35,76\% \\
TH1: Cold Start & Fold 3 & LSTM & 1.718,21 & 1.153,30 & 0,871 & 43,71\% \\
TH1: Cold Start & Fold 3 & 1D-CNN & 1.752,35 & 1.218,77 & 0,866 & 42,38\% \\
TH2: Warm Start & Fold 3 & LSTM & 1.711,22 & 1.140,11 & 0,873 & 37,75\% \\
TH2: Warm Start & Fold 3 & 1D-CNN & 1.766,27 & 1.188,66 & 0,864 & 42,38\% \\
\midrule
TH1: Cold Start & Holdout Test & Linear Regression & 1.235,78 & 903,82 & 0,924 & 37,43\% \\
TH1: Cold Start & Holdout Test & ARIMA(5,1,0) & 1.214,43 & 858,00 & 0,927 & 43,32\% \\
TH1: Cold Start & Holdout Test & LSTM & 1.314,12 & 1.003,28 & 0,914 & 37,43\% \\
TH1: Cold Start & Holdout Test & 1D-CNN & 1.338,91 & 987,34 & 0,911 & 37,97\% \\
TH2: Warm Start & Holdout Test & LSTM & 1.231,40 & 887,94 & 0,925 & 37,43\% \\
TH2: Warm Start & Holdout Test & 1D-CNN & 1.238,41 & 903,70 & 0,924 & 35,29\% \\
\end{longtable}
\endgroup

\section{Mở Rộng Dự Báo Đa Bước ($H = 5, 7$), Đối Chứng và Hiệu Năng Hệ Thống}

\subsection{Kiểm chứng siêu tham số trên Validation và hội tụ đa bước ($H = 5, 7$)}
Để bảo toàn nguyên tắc không chạm tập Holdout Test khi tinh chỉnh, quá trình dò siêu tham số đa bước ($H \in \{5, 7\}$) chỉ đánh giá trên tập Validation $[866..1051]$ với không gian \texttt{hidden\_dim/channels} $\in \{16, 32, 64\}$, \texttt{lr} $\in \{0{,}001, 0{,}002, 0{,}005\}$, \texttt{weight\_decay} $\in \{0, 10^{-4}\}$, \texttt{epochs} $\in \{20, 35\}$ cùng bộ tối ưu \texttt{AdamW} và \texttt{CosineAnnealingLR}. Kết quả tại Bảng \ref{tab:tuning} và Hình \ref{fig:val-audit} xác nhận cấu hình mặc định của \textbf{LSTM} (\texttt{hidden=32, lr=0.005, epochs=20}) đạt kết quả tốt nhất trên Validation ở cả $H = 5$ ($\text{Val } R^2 = 0{,}6727$) lẫn $H = 7$ ($\text{Val } R^2 = 0{,}5583$), tiệm cận sát mốc tuyến tính \texttt{ARIMA(5,1,0)}.

\begin{table}[H]
\centering
\caption{Kết quả kiểm chứng siêu tham số trên tập Validation (866--1051, sạch rò rỉ dữ liệu).}
\label{tab:tuning}
\small
\begin{tabularx}{\textwidth}{C{1.1cm}L{2.8cm}Y C{1.8cm} C{2.2cm}}
\toprule
\textbf{H} & \textbf{Mô hình} & \textbf{Cấu hình tốt nhất trên Validation} & \textbf{Val $R^2$} & \textbf{Val MAE (VND)} \\
\midrule
5 & ARIMA(5,1,0) & \texttt{order=(5,1,0)} (Mốc thống kê) & 0,6770 & 1.978,9 \\
5 & LSTM & \texttt{hidden=32, lr=0.005, wd=0.0, epochs=20} & 0,6727 & 2.006,6 \\
5 & 1D-CNN & \texttt{channels=32, lr=0.005, wd=1e-4, epochs=35} & 0,6719 & 2.025,7 \\
\midrule
7 & ARIMA(5,1,0) & \texttt{order=(5,1,0)} (Mốc thống kê) & 0,5640 & 2.296,1 \\
7 & LSTM & \texttt{hidden=32, lr=0.005, wd=1e-4, epochs=20} & 0,5583 & 2.327,0 \\
7 & 1D-CNN & \texttt{channels=16, lr=0.005, wd=1e-4, epochs=35} & 0,5417 & 2.385,9 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_val_hyperparam_audit.png}}
\caption{Đối chiếu cấu hình LSTM và 1D-CNN tốt nhất trên tập Validation so với mốc ARIMA(5,1,0).}
\label{fig:val-audit}
\end{figure}

Xu hướng hội tụ tương đồng được duy trì ở bài toán đa bước $H = 5$ và $H = 7$ (Hình \ref{fig:ms-curves}).

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_learning_curves.png}}
\caption{Đường cong HuberLoss tại Fold 3 cho $H = 1$: nhánh Expanding (trên) và Fixed Rolling (dưới).}
\label{fig:h1-curves}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_learning_curves.png}}
\caption{Đường cong HuberLoss đa bước tại Fold 3 cho $H = 5$ (trái) và $H = 7$ (phải).}
\label{fig:ms-curves}
\end{figure}

Bảng \ref{tab:appendix-learning} tóm tắt điểm epoch đạt Validation HuberLoss tốt nhất tại Fold 3 trên cả hai nhánh giao thức.

\begin{table}[H]
\centering
\caption{Tóm tắt epoch đạt Validation HuberLoss tốt nhất tại Fold 3 (từ 240 dòng lịch sử).}
\label{tab:appendix-learning}
\small
\begin{tabularx}{\textwidth}{L{3.4cm}C{1.2cm}Y C{2.2cm} R{2.4cm} R{2.4cm}}
\toprule
\textbf{Giao thức CV} & \textbf{H} & \textbf{Mô hình} & \textbf{Best Epoch} & \textbf{Train Loss} & \textbf{Val Loss} \\
\midrule
Expanding (\texttt{main}) & 1 & 1D-CNN & 17 & 0,000332 & 0,000220 \\
Expanding (\texttt{main}) & 1 & LSTM & 16 & 0,000321 & 0,000226 \\
Expanding (\texttt{main}) & 5 & 1D-CNN & 19 & 0,001102 & 0,000731 \\
Expanding (\texttt{main}) & 5 & LSTM & 18 & 0,001095 & 0,000726 \\
Expanding (\texttt{main}) & 7 & 1D-CNN & 18 & 0,001513 & 0,001013 \\
Expanding (\texttt{main}) & 7 & LSTM & 15 & 0,001489 & 0,000988 \\
\midrule
Rolling (\texttt{rolling}) & 1 & 1D-CNN & 18 & 0,000468 & 0,000232 \\
Rolling (\texttt{rolling}) & 1 & LSTM & 3 & 0,000263 & 0,000227 \\
Rolling (\texttt{rolling}) & 5 & 1D-CNN & 17 & 0,000845 & 0,000749 \\
Rolling (\texttt{rolling}) & 5 & LSTM & 8 & 0,000808 & 0,000726 \\
Rolling (\texttt{rolling}) & 7 & 1D-CNN & 19 & 0,001125 & 0,001005 \\
Rolling (\texttt{rolling}) & 7 & LSTM & 7 & 0,001050 & 0,000988 \\
\bottomrule
\end{tabularx}
\end{table}

% ------------------------------------------
% CHUONG 4: KET QUA THUC NGHIEM & HIEU NANG
% ------------------------------------------
\subsection{Mở rộng dự báo đa bước ($H = 5$ và $H = 7$, $L = 5$)}
Khi mở rộng chân trời dự báo từ đơn bước sang 5 phiên ($H = 5$) và 7 phiên ($H = 7$), bài toán bộc lộ rõ sự phân hóa năng lực giữa các họ mô hình (Bảng \ref{tab:multistep-results}). Ở mốc $H = 5$, \textbf{ARIMA(5,1,0)} vẫn giữ được độ chính xác mức giá tốt nhất ($\text{RMSE} = 2.099{,}07\text{ VND}$, $\text{MAE} = 1.531{,}34\text{ VND}$, $R^2 = 0{,}755$), theo sát là \textbf{LSTM} ($\text{MAE} = 1.535{,}37\text{ VND}$, $R^2 = 0{,}753$) nhưng \textbf{LSTM} vượt trội về khả năng bắt hướng ($\text{DA} = 49{,}62\%$).

Bước ngoặt diễn ra tại chân trời xa $H = 7$: \textbf{LSTM} trên không gian Log-Return $I(0)$ vươn lên \textbf{dẫn đầu tuyệt đối cả bốn chỉ số sai số mức giá} ($\text{RMSE} = 2.393{,}25\text{ VND}$, $\text{MAE} = 1.707{,}14\text{ VND}$, $\text{MAPE} = 2{,}34\%$, $R^2 = 0{,}665$), vượt qua cả \texttt{ARIMA(5,1,0)} ($R^2 = 0{,}660$) lẫn \texttt{Linear Regression} ($R^2 = 0{,}655$); đồng thời \textbf{1D-CNN} đạt \textbf{DA cao nhất bảng ($53{,}67\%$)}, theo sát là \textbf{LSTM ($53{,}43\%$)}.

\begin{table}[H]
\centering
\caption{Kết quả dự báo đa bước Direct Multi-Output ($H = 5$ và $H = 7$, $L = 5$) trên Holdout Test.}
\label{tab:multistep-results}
\small
\begin{tabularx}{\textwidth}{C{1.3cm}Y C{2.0cm} C{2.0cm} C{1.5cm} C{1.4cm} C{1.8cm}}
\toprule
\textbf{H} & \textbf{Mô hình} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{MAPE (\%)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
5 & Linear Regression & 2.114,38 & 1.558,24 & 2,15\% & 0,751 & 39,78\% \\
5 & ARIMA(5,1,0) & \textbf{2.099,07} & \textbf{1.531,34} & \textbf{2,11\%} & \textbf{0,755} & 45,14\% \\
5 & LSTM & 2.107,00 & 1.535,37 & 2,11\% & 0,753 & \textbf{49,62\%} \\
5 & 1D-CNN & 2.147,19 & 1.599,21 & 2,20\% & 0,743 & 44,37\% \\
\midrule
7 & Linear Regression & 2.429,85 & 1.768,22 & 2,44\% & 0,655 & 39,86\% \\
7 & ARIMA(5,1,0) & 2.411,39 & 1.736,70 & 2,39\% & 0,660 & 45,15\% \\
7 & LSTM & \textbf{2.393,25} & \textbf{1.707,14} & \textbf{2,34\%} & \textbf{0,665} & 53,43\% \\
7 & 1D-CNN & 2.439,72 & 1.737,54 & 2,38\% & 0,652 & \textbf{53,67\%} \\
\bottomrule
\end{tabularx}
\end{table}

Khi bóc tách sự lan truyền sai số theo từng bước từ $h = 1$ đến $h = 7$ (Hình \ref{fig:step-error}), tốc độ tăng sai số của \textbf{LSTM} (đường cam) chậm dần ở nửa sau chân trời: từ $h = 5$ ($1.922{,}75\text{ VND}$) đến $h = 6$ ($2.121{,}00\text{ VND}$) và $h = 7$ ($2.305{,}49\text{ VND}$), MAE của LSTM thấp hơn toàn bộ ba mô hình còn lại. Cần phân biệt rõ: giá trị $2.305{,}49\text{ VND}$ là MAE đo riêng tại bước đích $h = 7$, còn giá trị $1.707{,}14\text{ VND}$ trong Bảng \ref{tab:multistep-results} là MAE gộp trên cả bảy vị trí đầu ra $h = 1 \dots 7$. Hình \ref{fig:ms-traj} và hai ma trận nhiệt đa bước (Hình \ref{fig:h5-heatmap}, Hình \ref{fig:h7-heatmap}) củng cố tính nhất quán của phát hiện này trên toàn bộ các fold kiểm định chéo.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_h5_vs_h7_trajectories.png}}
\caption{Quỹ đạo dự báo tại điểm đích $t+H$ trên 100 phiên Holdout cuối: $H = 5$ (trái) và $H = 7$ (phải).}
\label{fig:ms-traj}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_error_progression_by_step.png}}
\caption{Sự lan truyền sai số MAE theo từng bước dự báo từ $h = 1$ đến $h = 7$.}
\label{fig:step-error}
\end{figure}

Số liệu chi tiết sai số MAE tại từng bước từ $h = 1$ đến $h = 7$ được ghi nhận trong Bảng \ref{tab:appendix-step-mae}.

\begin{table}[H]
\centering
\caption{Sai số MAE (VND) theo từng bước dự báo từ $h = 1$ đến $h = 7$ trên Holdout Test.}
\label{tab:appendix-step-mae}
\small
\begin{tabularx}{\textwidth}{C{1.8cm}R{3.4cm}R{3.2cm}R{3.0cm}Y}
\toprule
\textbf{Bước $h$} & \textbf{Linear Regression} & \textbf{ARIMA(5,1,0)} & \textbf{LSTM} & \textbf{1D-CNN} \\
\midrule
$h=1$ & 853,40 & \textbf{852,80} & 865,41 & 1.000,71 \\
$h=2$ & 1.356,14 & 1.351,21 & 1.349,81 & \textbf{1.318,70} \\
$h=3$ & 1.632,66 & 1.609,78 & 1.624,20 & \textbf{1.604,62} \\
$h=4$ & 1.824,23 & 1.790,52 & 1.761,32 & \textbf{1.736,34} \\
$h=5$ & 2.022,98 & 1.979,55 & \textbf{1.922,75} & 1.944,81 \\
$h=6$ & 2.248,59 & 2.192,51 & \textbf{2.121,00} & 2.156,16 \\
$h=7$ & 2.439,52 & 2.380,51 & \textbf{2.305,49} & 2.401,43 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h5_cv_heatmap_summary.png}}
\caption{Ma trận nhiệt $R^2$ đa bước $H = 5$ qua các fold của Expanding và Rolling CV.}
\label{fig:h5-heatmap}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h7_cv_heatmap_summary.png}}
\caption{Ma trận nhiệt $R^2$ đa bước $H = 7$ qua các fold của Expanding và Rolling CV.}
\label{fig:h7-heatmap}
\end{figure}

Bảng \ref{tab:appendix-h5-cv} và Bảng \ref{tab:appendix-h7-cv} liệt kê đầy đủ kết quả từng Fold và Holdout Test cho bài toán đa bước $H = 5$ và $H = 7$.

\begingroup
\footnotesize
\begin{longtable}{L{1.8cm}L{1.8cm}L{1.6cm}L{2.7cm}R{1.6cm}R{1.6cm}C{1.0cm}C{1.2cm}}
\caption{Kết quả chi tiết Walk-Forward CV đa bước tại $H = 5$ (Expanding và Rolling).}\label{tab:appendix-h5-cv}\\
\toprule
\textbf{Nhánh CV} & \textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endfirsthead
\caption[]{Kết quả chi tiết Walk-Forward CV đa bước tại $H = 5$ (tiếp theo).}\\
\toprule
\textbf{Nhánh CV} & \textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endhead
\bottomrule
\endfoot
Expanding & TH1 Cold & Fold 1 & Linear Regression & 4.697,83 & 3.272,60 & 0,626 & 47,12\% \\
Expanding & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 4.620,35 & 3.185,87 & 0,639 & 54,93\% \\
Expanding & TH1 Cold & Fold 1 & LSTM & 4.683,48 & 3.254,56 & 0,629 & 50,41\% \\
Expanding & TH1 Cold & Fold 1 & 1D-CNN & 4.760,47 & 3.310,81 & 0,616 & 48,36\% \\
Expanding & TH1 Cold & Fold 2 & Linear Regression & 3.622,13 & 2.531,05 & 0,923 & 43,56\% \\
Expanding & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 3.613,51 & 2.505,21 & 0,924 & 42,88\% \\
Expanding & TH1 Cold & Fold 2 & LSTM & 4.076,02 & 2.900,47 & 0,903 & 41,10\% \\
Expanding & TH1 Cold & Fold 2 & 1D-CNN & 3.698,54 & 2.627,51 & 0,920 & 43,01\% \\
Expanding & TH1 Cold & Fold 3 & Linear Regression & 3.034,68 & 2.048,42 & 0,608 & 53,74\% \\
Expanding & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3.060,02 & 2.052,72 & 0,601 & 51,97\% \\
Expanding & TH1 Cold & Fold 3 & LSTM & 3.104,15 & 2.079,45 & 0,590 & 50,61\% \\
Expanding & TH1 Cold & Fold 3 & 1D-CNN & 3.066,20 & 2.119,87 & 0,600 & 44,63\% \\
Expanding & TH1 Cold & Holdout & Linear Regression & 2.114,55 & 1.555,86 & 0,751 & 39,56\% \\
Expanding & TH1 Cold & Holdout & ARIMA(5,1,0) & 2.099,64 & 1.531,99 & 0,755 & 45,46\% \\
Expanding & TH1 Cold & Holdout & LSTM & 2.199,66 & 1.634,33 & 0,731 & 43,72\% \\
Expanding & TH1 Cold & Holdout & 1D-CNN & 2.089,03 & 1.517,93 & 0,757 & 51,58\% \\
\midrule
Rolling & TH1 Cold & Fold 1 & Linear Regression & 4.697,83 & 3.272,60 & 0,626 & 47,12\% \\
Rolling & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 4.620,35 & 3.185,87 & 0,639 & 54,93\% \\
Rolling & TH1 Cold & Fold 1 & LSTM & 4.660,66 & 3.224,04 & 0,632 & 50,68\% \\
Rolling & TH1 Cold & Fold 1 & 1D-CNN & 4.760,47 & 3.310,81 & 0,616 & 48,36\% \\
Rolling & TH1 Cold & Fold 2 & Linear Regression & 3.642,52 & 2.546,08 & 0,922 & 40,41\% \\
Rolling & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 3.630,56 & 2.511,82 & 0,923 & 43,15\% \\
Rolling & TH1 Cold & Fold 2 & LSTM & 3.772,04 & 2.668,64 & 0,917 & 41,37\% \\
Rolling & TH1 Cold & Fold 2 & 1D-CNN & 4.056,22 & 2.901,61 & 0,904 & 39,32\% \\
Rolling & TH1 Cold & Fold 3 & Linear Regression & 3.028,10 & 2.088,18 & 0,610 & 45,71\% \\
Rolling & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3.071,84 & 2.071,09 & 0,598 & 43,54\% \\
Rolling & TH1 Cold & Fold 3 & LSTM & 3.080,53 & 2.065,06 & 0,596 & 47,62\% \\
Rolling & TH1 Cold & Fold 3 & 1D-CNN & 3.143,16 & 2.094,06 & 0,580 & 50,88\% \\
Rolling & TH1 Cold & Holdout & Linear Regression & 2.308,79 & 1.762,55 & 0,703 & 37,92\% \\
Rolling & TH1 Cold & Holdout & ARIMA(5,1,0) & 2.098,39 & 1.529,85 & 0,755 & 45,57\% \\
Rolling & TH1 Cold & Holdout & LSTM & 2.165,56 & 1.612,69 & 0,739 & 39,34\% \\
Rolling & TH1 Cold & Holdout & 1D-CNN & 2.162,67 & 1.601,54 & 0,740 & 42,40\% \\
\midrule
Expanding & TH2 Warm & Fold 1 & LSTM & 4.688,62 & 3.237,12 & 0,628 & 48,49\% \\
Expanding & TH2 Warm & Fold 1 & 1D-CNN & 4.661,46 & 3.262,18 & 0,632 & 50,55\% \\
Expanding & TH2 Warm & Fold 2 & LSTM & 3.780,02 & 2.649,95 & 0,916 & 38,90\% \\
Expanding & TH2 Warm & Fold 2 & 1D-CNN & 3.636,88 & 2.572,46 & 0,923 & 44,66\% \\
Expanding & TH2 Warm & Fold 3 & LSTM & 3.080,03 & 2.074,23 & 0,596 & 45,85\% \\
Expanding & TH2 Warm & Fold 3 & 1D-CNN & 3.132,62 & 2.122,30 & 0,582 & 51,16\% \\
Expanding & TH2 Warm & Holdout & LSTM & 2.125,76 & 1.585,27 & 0,748 & 49,29\% \\
Expanding & TH2 Warm & Holdout & 1D-CNN & 2.336,73 & 1.790,40 & 0,696 & 37,92\% \\
Rolling & TH2 Warm & Fold 1 & LSTM & 4.688,62 & 3.237,12 & 0,628 & 48,49\% \\
Rolling & TH2 Warm & Fold 1 & 1D-CNN & 4.661,46 & 3.262,18 & 0,632 & 50,55\% \\
Rolling & TH2 Warm & Fold 2 & LSTM & 3.690,60 & 2.580,47 & 0,920 & 39,04\% \\
Rolling & TH2 Warm & Fold 2 & 1D-CNN & 3.739,78 & 2.676,59 & 0,918 & 39,04\% \\
Rolling & TH2 Warm & Fold 3 & LSTM & 3.086,13 & 2.089,47 & 0,595 & 45,58\% \\
Rolling & TH2 Warm & Fold 3 & 1D-CNN & 3.087,35 & 2.112,70 & 0,594 & 45,58\% \\
Rolling & TH2 Warm & Holdout & LSTM & 2.120,88 & 1.560,59 & 0,750 & 39,56\% \\
Rolling & TH2 Warm & Holdout & 1D-CNN & 2.129,93 & 1.533,12 & 0,748 & 48,42\% \\
\end{longtable}
\endgroup

\begingroup
\footnotesize
\begin{longtable}{L{1.8cm}L{1.8cm}L{1.6cm}L{2.7cm}R{1.6cm}R{1.6cm}C{1.0cm}C{1.2cm}}
\caption{Kết quả chi tiết Walk-Forward CV đa bước tại $H = 7$ (Expanding và Rolling).}\label{tab:appendix-h7-cv}\\
\toprule
\textbf{Nhánh CV} & \textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endfirsthead
\caption[]{Kết quả chi tiết Walk-Forward CV đa bước tại $H = 7$ (tiếp theo).}\\
\toprule
\textbf{Nhánh CV} & \textbf{Chiến lược} & \textbf{Giai đoạn} & \textbf{Mô hình} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endhead
\bottomrule
\endfoot
Expanding & TH1 Cold & Fold 1 & Linear Regression & 5.391,18 & 3.790,20 & 0,492 & 45,63\% \\
Expanding & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 5.215,89 & 3.628,58 & 0,524 & 56,94\% \\
Expanding & TH1 Cold & Fold 1 & LSTM & 5.370,84 & 3.803,98 & 0,496 & 45,93\% \\
Expanding & TH1 Cold & Fold 1 & 1D-CNN & 5.486,81 & 3.871,04 & 0,474 & 48,51\% \\
Expanding & TH1 Cold & Fold 2 & Linear Regression & 4.246,18 & 2.926,40 & 0,894 & 44,84\% \\
Expanding & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 4.244,58 & 2.916,30 & 0,894 & 42,66\% \\
Expanding & TH1 Cold & Fold 2 & LSTM & 4.485,75 & 3.121,47 & 0,882 & 40,28\% \\
Expanding & TH1 Cold & Fold 2 & 1D-CNN & 4.473,49 & 3.119,20 & 0,883 & 42,56\% \\
Expanding & TH1 Cold & Fold 3 & Linear Regression & 3.548,64 & 2.379,38 & 0,468 & 52,12\% \\
Expanding & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3.578,13 & 2.382,19 & 0,459 & 52,32\% \\
Expanding & TH1 Cold & Fold 3 & LSTM & 3.605,19 & 2.422,03 & 0,450 & 46,11\% \\
Expanding & TH1 Cold & Fold 3 & 1D-CNN & 3.632,22 & 2.408,36 & 0,442 & 52,12\% \\
Expanding & TH1 Cold & Holdout & Linear Regression & 2.432,04 & 1.771,01 & 0,654 & 39,94\% \\
Expanding & TH1 Cold & Holdout & ARIMA(5,1,0) & 2.411,81 & 1.737,26 & 0,660 & 45,22\% \\
Expanding & TH1 Cold & Holdout & LSTM & 2.464,28 & 1.815,08 & 0,645 & 38,67\% \\
Expanding & TH1 Cold & Holdout & 1D-CNN & 2.407,85 & 1.750,78 & 0,661 & 46,25\% \\
\midrule
Rolling & TH1 Cold & Fold 1 & Linear Regression & 5.391,18 & 3.790,20 & 0,492 & 45,63\% \\
Rolling & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 5.215,89 & 3.628,58 & 0,524 & 56,94\% \\
Rolling & TH1 Cold & Fold 1 & LSTM & 5.442,13 & 3.882,62 & 0,482 & 45,93\% \\
Rolling & TH1 Cold & Fold 1 & 1D-CNN & 5.486,81 & 3.871,04 & 0,474 & 48,51\% \\
Rolling & TH1 Cold & Fold 2 & Linear Regression & 4.287,79 & 2.950,05 & 0,892 & 43,45\% \\
Rolling & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 4.265,96 & 2.925,96 & 0,893 & 42,16\% \\
Rolling & TH1 Cold & Fold 2 & LSTM & 4.644,83 & 3.283,08 & 0,873 & 40,28\% \\
Rolling & TH1 Cold & Fold 2 & 1D-CNN & 4.616,16 & 3.224,49 & 0,875 & 42,86\% \\
Rolling & TH1 Cold & Fold 3 & Linear Regression & 3.536,40 & 2.439,78 & 0,471 & 45,12\% \\
Rolling & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3.595,53 & 2.401,97 & 0,453 & 44,53\% \\
Rolling & TH1 Cold & Fold 3 & LSTM & 3.678,71 & 2.587,03 & 0,428 & 42,56\% \\
Rolling & TH1 Cold & Fold 3 & 1D-CNN & 3.620,73 & 2.419,59 & 0,446 & 51,53\% \\
Rolling & TH1 Cold & Holdout & Linear Regression & 2.725,46 & 2.088,05 & 0,565 & 37,88\% \\
Rolling & TH1 Cold & Holdout & ARIMA(5,1,0) & 2.411,16 & 1.735,18 & 0,660 & 46,65\% \\
Rolling & TH1 Cold & Holdout & LSTM & 2.424,63 & 1.745,22 & 0,656 & 47,43\% \\
Rolling & TH1 Cold & Holdout & 1D-CNN & 2.456,71 & 1.786,98 & 0,647 & 47,59\% \\
\midrule
Expanding & TH2 Warm & Fold 1 & LSTM & 5.606,85 & 3.949,25 & 0,450 & 47,62\% \\
Expanding & TH2 Warm & Fold 1 & 1D-CNN & 5.368,04 & 3.778,36 & 0,496 & 50,50\% \\
Expanding & TH2 Warm & Fold 2 & LSTM & 4.425,88 & 3.092,24 & 0,885 & 40,28\% \\
Expanding & TH2 Warm & Fold 2 & 1D-CNN & 4.561,61 & 3.159,99 & 0,878 & 45,14\% \\
Expanding & TH2 Warm & Fold 3 & LSTM & 3.603,29 & 2.434,84 & 0,451 & 43,25\% \\
Expanding & TH2 Warm & Fold 3 & 1D-CNN & 3.858,31 & 2.713,75 & 0,371 & 42,36\% \\
Expanding & TH2 Warm & Holdout & LSTM & 2.488,80 & 1.846,34 & 0,638 & 37,33\% \\
Expanding & TH2 Warm & Holdout & 1D-CNN & 2.605,75 & 1.946,53 & 0,603 & 41,75\% \\
Rolling & TH2 Warm & Fold 1 & LSTM & 5.606,85 & 3.949,25 & 0,450 & 47,62\% \\
Rolling & TH2 Warm & Fold 1 & 1D-CNN & 5.368,04 & 3.778,36 & 0,496 & 50,50\% \\
Rolling & TH2 Warm & Fold 2 & LSTM & 4.309,07 & 2.960,55 & 0,891 & 44,84\% \\
Rolling & TH2 Warm & Fold 2 & 1D-CNN & 4.770,20 & 3.387,18 & 0,866 & 40,67\% \\
Rolling & TH2 Warm & Fold 3 & LSTM & 3.628,99 & 2.500,62 & 0,443 & 42,56\% \\
Rolling & TH2 Warm & Fold 3 & 1D-CNN & 3.662,05 & 2.447,99 & 0,433 & 51,33\% \\
Rolling & TH2 Warm & Holdout & LSTM & 2.422,10 & 1.756,24 & 0,657 & 42,94\% \\
Rolling & TH2 Warm & Holdout & 1D-CNN & 2.443,94 & 1.774,69 & 0,651 & 46,49\% \\
\end{longtable}
\endgroup

\subsection{Đối chiếu Direct Multi-Output với Recursive Cuốn chiếu (``4 cũ + 1 mới'')}
Thí nghiệm tại \texttt{scripts/run\_recursive\_vs\_direct.py} đặt lên bàn cân hai chiến lược sinh chuỗi đa bước trên cùng Holdout Test: \textbf{Direct} (xuất thẳng vector $H$ bước từ cửa sổ $L = 5$ thật) và \textbf{Recursive Rollout} (dùng checkpoint $H = 1$ dự báo $\hat{P}_{t+1}$, trượt bỏ phiên cũ nhất để ghép 4 phiên cũ + 1 phiên vừa dự báo làm đầu vào lặp $H$ vòng). Bảng \ref{tab:direct-rec} và Hình \ref{fig:direct-rec} bộc lộ sự đánh đổi rõ rệt:
\begin{itemize}[leftmargin=1.2cm]
    \item Tại $H = 5$, \textbf{LSTM Recursive} giảm được MAE xuống $1.527{,}14\text{ VND}$ và nâng DA lên \textbf{57,16\%} (so với $49{,}62\%$ của Direct), dù $R^2$ giảm nhẹ từ $0{,}753$ xuống $0{,}732$.
    \item Tại $H = 7$, \textbf{Direct Multi-Output} vượt trội về độ ổn định và tốc độ (nhanh hơn $5{,}6\times$ trên LSTM). Đặc biệt, \textbf{1D-CNN Recursive} bị bùng nổ sai số cộng dồn nghiêm trọng: MAE tăng vọt $+45{,}8\%$ lên $2.532{,}85\text{ VND}$ và $R^2$ tụt xuống $0{,}408$ (đường nét đứt đỏ vọt lên trên Hình \ref{fig:direct-rec}). Nguyên nhân gốc rễ nằm ở chỗ đầu vào 5 giá chỉ tạo ra 4 điểm \texttt{log\_return}; khi đi qua lớp \texttt{Conv1d + MaxPool1d(2)}, tín hiệu bị nén xuống còn 2 điểm đặc trưng, khiến sai số ở bước đầu khuếch đại mạnh qua 7 vòng hồi quy lặp.
\end{itemize}

\begin{table}[H]
\centering
\caption{Đối chiếu Direct Multi-Output và Recursive cuốn chiếu (``4 cũ + 1 mới'') trên Holdout Test.}
\label{tab:direct-rec}
\small
\begin{tabularx}{\textwidth}{C{1.1cm}L{2.7cm}Y R{1.6cm} R{1.6cm} C{1.1cm} C{1.3cm} C{1.5cm}}
\toprule
\textbf{H} & \textbf{Mô hình} & \textbf{Chiến lược đa bước} & \chdr{RMSE\\(VND)} & \chdr{MAE\\(VND)} & \textbf{$R^2$} & \textbf{DA (\%)} & \chdr{P50\\(ms)} \\
\midrule
5 & Linear Regression & Direct Multi-Output & 2.114,38 & 1.558,24 & 0,751 & 39,78\% & \textbf{0,072} \\
5 & Linear Regression & Recursive (4 cũ + 1 mới) & 2.105,64 & 1.550,31 & 0,753 & 40,87\% & 0,388 \\
5 & ARIMA(5,1,0) & Recursive (Kalman/AR) & \textbf{2.099,07} & 1.531,34 & \textbf{0,755} & 45,14\% & 3,412 \\
5 & LSTM & Direct Multi-Output & 2.107,00 & 1.535,37 & 0,753 & 49,62\% & 0,814 \\
5 & LSTM & Recursive (4 cũ + 1 mới) & 2.193,35 & \textbf{1.527,14} & 0,732 & \textbf{57,16\%} & 4,525 \\
5 & 1D-CNN & Direct Multi-Output & 2.147,19 & 1.599,21 & 0,743 & 44,37\% & 0,565 \\
5 & 1D-CNN & Recursive (4 cũ + 1 mới) & 2.571,07 & 2.020,61 & 0,632 & 35,63\% & 2,295 \\
\midrule
7 & Linear Regression & Direct Multi-Output & 2.429,85 & 1.768,22 & 0,655 & 39,86\% & \textbf{0,070} \\
7 & Linear Regression & Recursive (4 cũ + 1 mới) & 2.430,96 & 1.765,94 & 0,654 & 40,73\% & 0,504 \\
7 & ARIMA(5,1,0) & Recursive (Kalman/AR) & 2.411,39 & 1.736,70 & 0,660 & 45,15\% & 17,268 \\
7 & LSTM & Direct Multi-Output & \textbf{2.393,25} & \textbf{1.707,14} & \textbf{0,665} & 53,43\% & 1,060 \\
7 & LSTM & Recursive (4 cũ + 1 mới) & 2.581,26 & 1.789,63 & 0,610 & \textbf{57,93\%} & 5,935 \\
7 & 1D-CNN & Direct Multi-Output & 2.439,72 & 1.737,54 & 0,652 & 53,67\% & 0,952 \\
7 & 1D-CNN & Recursive (4 cũ + 1 mới) & 3.181,99 & 2.532,85 & 0,408 & 35,91\% & 3,262 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_direct_vs_recursive_comparison.png}}
\caption{So sánh MAE tổng hợp và đường lan truyền sai số $h = 1 \dots 7$ giữa Direct (nét liền) và Recursive (nét đứt).}
\label{fig:direct-rec}
\end{figure}

\subsection{Đối chứng hậu kiểm ba cấu hình đầu vào}
Thí nghiệm \texttt{scripts/run\_input\_ablation.py} so sánh ba cách biểu diễn đầu vào cho \textbf{LSTM} và \textbf{1D-CNN}: (1) \texttt{1F log\_return} (\texttt{input\_dim=1}), (2) bộ \texttt{4F I(0)} (\texttt{input\_dim=4}), và (3) \texttt{1F Close gốc} chuẩn hóa \texttt{MinMaxScaler}. Hình \ref{fig:ablation} cho thấy ở $H = 1$, \texttt{4F} nhỉnh hơn rất nhẹ (\texttt{LSTM} đạt $R^2 = 0{,}928$ so với $0{,}925$), nhưng khi kéo dài lên $H = 5$ và $H = 7$, \texttt{1F log\_return} giữ độ ổn định cao nhất ($R^2 = 0{,}757$ và $0{,}662$), trong khi \texttt{4F} bị nhiễu từ thanh khoản ngắn hạn làm $R^2$ tụt xuống $0{,}428$ ở $H = 7$. Đặc biệt, nhánh \texttt{Close gốc} sụp đổ hoàn toàn trên LSTM ở $H = 7$ ($R^2 = -0{,}182$, $\text{MAE} = 3.927{,}48\text{ VND}$) do hiện tượng \textit{Out-of-Distribution Shift}. Lưu ý về mặt phương pháp luận: thí nghiệm đối chứng này được chạy hậu kiểm trực tiếp trên Holdout Test chứ không qua bước chọn đặc trưng trên Validation, vì vậy đóng vai trò phân tích kiểm chứng giải thích chứ không dùng để tuyển chọn mô hình.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_input_ablation_comparison.png}}
\caption{Đối chứng hậu kiểm $R^2$ trên Holdout Test giữa 3 cách biểu diễn đầu vào: 1F log\_return (xanh lá), 4F $I(0)$ (xanh dương) và Close gốc (đỏ).}
\label{fig:ablation}
\end{figure}

Toàn bộ 18 dòng số liệu đối chứng của ba cấu hình đầu vào trên Holdout Test được tổng hợp tại Bảng \ref{tab:appendix-ablation}.

\begin{table}[H]
\centering
\caption{Toàn bộ kết quả đối chứng hậu kiểm 3 cấu hình đầu vào trên Holdout Test.}
\label{tab:appendix-ablation}
\footnotesize
\begin{tabularx}{\textwidth}{C{0.9cm}Y L{1.5cm} R{1.6cm} R{1.6cm} C{1.1cm} C{1.2cm} C{1.3cm}}
\toprule
\textbf{H} & \textbf{Cấu hình đầu vào} & \textbf{Mô hình} & \chdr{RMSE\\(VND)} & \chdr{MAE\\(VND)} & \chdr{MAPE\\(\%)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
1 & 1F: \texttt{log\_return} (\texttt{dim=1}) & LSTM & 1.230,70 & 892,85 & 1,22 & 0,925 & 48,66\% \\
1 & 1F: \texttt{log\_return} (\texttt{dim=1}) & 1D-CNN & 1.360,01 & 1.052,46 & 1,45 & 0,908 & 37,43\% \\
1 & 4F: 4 Đặc trưng $I(0)$ (\texttt{dim=4}) & LSTM & 1.200,76 & 860,29 & 1,18 & 0,928 & 47,59\% \\
1 & 4F: 4 Đặc trưng $I(0)$ (\texttt{dim=4}) & 1D-CNN & 1.287,58 & 940,49 & 1,29 & 0,918 & 42,78\% \\
1 & 1F: \texttt{Close} gốc (\texttt{MinMax}) & LSTM & 1.943,85 & 1.377,79 & 1,88 & 0,812 & 48,13\% \\
1 & 1F: \texttt{Close} gốc (\texttt{MinMax}) & 1D-CNN & 2.139,29 & 1.782,96 & 2,42 & 0,772 & 40,64\% \\
\midrule
5 & 1F: \texttt{log\_return} (\texttt{dim=1}) & LSTM & 2.088,33 & 1.504,64 & 2,07 & 0,757 & 50,38\% \\
5 & 1F: \texttt{log\_return} (\texttt{dim=1}) & 1D-CNN & 2.207,80 & 1.668,64 & 2,30 & 0,729 & 38,14\% \\
5 & 4F: 4 Đặc trưng $I(0)$ (\texttt{dim=4}) & LSTM & 2.498,24 & 1.854,25 & 2,55 & 0,653 & 43,93\% \\
5 & 4F: 4 Đặc trưng $I(0)$ (\texttt{dim=4}) & 1D-CNN & 2.205,10 & 1.653,77 & 2,28 & 0,729 & 43,83\% \\
5 & 1F: \texttt{Close} gốc (\texttt{MinMax}) & LSTM & 3.481,45 & 2.935,23 & 4,08 & 0,325 & 36,61\% \\
5 & 1F: \texttt{Close} gốc (\texttt{MinMax}) & 1D-CNN & 2.221,68 & 1.636,75 & 2,27 & 0,725 & 49,73\% \\
\midrule
7 & 1F: \texttt{log\_return} (\texttt{dim=1}) & LSTM & 2.401,98 & 1.729,46 & 2,38 & 0,662 & 51,30\% \\
7 & 1F: \texttt{log\_return} (\texttt{dim=1}) & 1D-CNN & 2.430,69 & 1.712,44 & 2,34 & 0,654 & 56,91\% \\
7 & 4F: 4 Đặc trưng $I(0)$ (\texttt{dim=4}) & LSTM & 3.127,93 & 2.343,49 & 3,23 & 0,428 & 37,02\% \\
7 & 4F: 4 Đặc trưng $I(0)$ (\texttt{dim=4}) & 1D-CNN & 2.603,77 & 1.815,15 & 2,48 & 0,603 & 52,57\% \\
7 & 1F: \texttt{Close} gốc (\texttt{MinMax}) & LSTM & 4.495,48 & 3.927,48 & 5,44 & $-0{,}182$ & 37,41\% \\
7 & 1F: \texttt{Close} gốc (\texttt{MinMax}) & 1D-CNN & 2.797,43 & 2.098,84 & 2,85 & 0,542 & 54,62\% \\
\bottomrule
\end{tabularx}
\end{table}

\subsection{Hiệu năng tính toán, độ trễ suy luận và tiêu thụ tài nguyên}
Toàn bộ phép đo phần cứng thực thi qua \texttt{scripts/run\_benchmark\_resources.py} trên CPU 20 luồng logical (\texttt{Intel64 Family 6 Model 186 Stepping 2}), PyTorch \texttt{2.14.0+cpu} (14 threads), RAM hệ thống $15{,}63\text{ GB}$ (không dùng GPU/CUDA). Bảng \ref{tab:benchmark-summary} và Hình \ref{fig:benchmark} tóm tắt bốn mặt bằng chi phí:
\begin{itemize}[leftmargin=1.2cm]
    \item \textbf{Độ trễ một lần suy luận ($B = 1, L = 5$):} \textbf{Linear Regression} nhanh nhất ($0{,}055$--$0{,}075\text{ ms}$), tiếp theo là \textbf{1D-CNN} ($0{,}120$--$0{,}197\text{ ms}$) và \textbf{LSTM} ($0{,}198$--$0{,}319\text{ ms}$). Ngược lại, \textbf{ARIMA(5,1,0)} tốn tới $2{,}236$--$2{,}651\text{ ms}$/mẫu (chậm hơn $8{,}8\times$--$22\times$) vì mỗi truy vấn phải kích hoạt bộ lọc Kalman \texttt{apply(refit=False)}.
    \item \textbf{Dung lượng lưu trữ và suy luận theo lô:} Trọng số PyTorch của \textbf{1D-CNN} chỉ chiếm $13{,}62$--$14{,}00\text{ KB}$ và \textbf{LSTM} chiếm $55{,}15$--$55{,}90\text{ KB}$ trên đĩa, xử lý toàn bộ tập Test chỉ trong $1{,}73$--$3{,}87\text{ ms}$. Trong khi đó, tệp \texttt{.pkl} của \textbf{ARIMA(5,1,0)} phình tới \textbf{5.644,77 KB} ($\approx 5{,}51\text{ MB}$) do phải tuần tự hóa ma trận hiệp phương sai Kalman cùng 866 phiên lịch sử, và tốn gần $1{,}2\text{ giây}$ cho một lượt đánh giá tuần tự toàn tập Test.
\end{itemize}

\begin{table}[H]
\centering
\caption{Benchmark hiệu năng tính toán và tài nguyên trên CPU cho cả 3 chân trời $H \in \{1, 5, 7\}$.}
\label{tab:benchmark-summary}
\small
\begin{tabularx}{\textwidth}{C{0.9cm}Y R{1.4cm} R{1.7cm} R{1.4cm} R{1.6cm} R{1.8cm} R{1.6cm}}
\toprule
\textbf{H} & \textbf{Mô hình} & \chdr{Tham\\số} & \chdr{Artifact\\(KB)} & \chdr{Train\\(s)} & \chdr{P50 $B=1$\\(ms)} & \chdr{Thông lượng\\(mẫu/s)} & \chdr{Batch\\(ms)} \\
\midrule
1 & Linear Regression & 6 & 0,63 & 0,0031 & \textbf{0,0548} & 17.639,6 & 0,223 \\
1 & ARIMA(5,1,0) & 6 & 5.644,77 & 0,0915 & 2,6044 & 367,2 & 1.197,225 \\
1 & LSTM & 12.961 & 55,15 & 2,0183 & 0,3189 & 2.900,4 & 3,869 \\
1 & 1D-CNN & 1.793 & 13,62 & 2,2048 & 0,1966 & 3.769,7 & 2,037 \\
\midrule
5 & Linear Regression & 30 & 1,35 & 0,0028 & \textbf{0,0754} & 13.341,1 & 0,217 \\
5 & ARIMA(5,1,0) & 6 & 5.644,77 & 0,0898 & 2,6514 & 365,9 & 1.201,504 \\
5 & LSTM & 13.093 & 55,65 & 1,6945 & 0,1977 & 4.640,7 & 1,927 \\
5 & 1D-CNN & 1.861 & 13,87 & 1,8106 & 0,1200 & 8.006,6 & 2,091 \\
\midrule
7 & Linear Regression & 42 & 1,71 & 0,0026 & \textbf{0,0666} & 13.887,6 & 0,198 \\
7 & ARIMA(5,1,0) & 6 & 5.644,77 & 0,0750 & 2,2362 & 442,4 & 1.194,021 \\
7 & LSTM & 13.159 & 55,90 & 1,6978 & 0,2547 & 3.746,7 & 2,113 \\
7 & 1D-CNN & 1.895 & 14,00 & 1,7257 & 0,1275 & 7.080,9 & 1,731 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_runtime_resource_benchmark.png}}
\caption{Đối chiếu độ trễ P50 (A), thời gian huấn luyện (B), dung lượng checkpoint (C) và đỉnh cấp phát RAM Python khi suy luận (D).}
\label{fig:benchmark}
\end{figure}

Chi tiết cấu hình phần cứng và phiên bản thư viện tại thời điểm đo benchmark được ghi nhận tại Bảng \ref{tab:appendix-env}.

\begin{table}[H]
\centering
\caption{Thông số môi trường phần cứng và phiên bản thư viện thực thi.}
\label{tab:appendix-env}
\small
\begin{tabularx}{\textwidth}{L{5.2cm}Y}
\toprule
\textbf{Thành phần hệ thống} & \textbf{Giá trị thực đo} \\
\midrule
Hệ điều hành & Windows-11-10.0.26300-SP0 \\
Bộ vi xử lý (CPU) & Intel64 Family 6 Model 186 Stepping 2, GenuineIntel \\
GPU / CUDA & Không có (CPU-only, \texttt{cuda\_available: false}) \\
Số luồng CPU / PyTorch Threads & 20 logical cores / 14 torch threads \\
RAM hệ thống / RSS tiến trình & 15,63 GB / 545,46 MB \\
Ngôn ngữ \& Thư viện lõi & Python 3.13.15; PyTorch 2.14.0+cpu; NumPy 2.5.3; Pandas 3.0.5 \\
Thư viện ML / Thống kê / Kiểm thử & scikit-learn 1.9.1; statsmodels 0.15.0; SciPy 1.18.1; Optuna 4.9.0; PyTest 9.1.1 \\
\bottomrule
\end{tabularx}
\end{table}

\subsection{Giao diện Web Streamlit (\texttt{app.py}), hướng dẫn sử dụng và kiểm thử tự động}
Toàn bộ các checkpoint đã huấn luyện và kiểm chứng được đăng ký tại \code{outputs/published/models/registry.json} để phục vụ trực tiếp trên ứng dụng Web \textbf{StockVision -- Streamlit (\texttt{app.py})}. Người dùng khởi chạy hệ thống từ thư mục gốc dự án bằng lệnh \texttt{streamlit run app.py}. Giao diện được tổ chức thành một thanh cấu hình bên trái (\textit{Sidebar}) và ba phân hệ chức năng chính (\textit{Tab 1--3}):

\subsubsection*{1. Thanh Cấu Hình Mô Hình \& Hiển Thị (Sidebar)}
Ở cột bên trái (Hình~\ref{fig:app-tab1-overview}), hệ thống khóa cố định mã cổ phiếu \texttt{CTR.VN (HOSE · VND)} và cửa sổ nhìn lại $L = 5$ phiên, đồng thời cung cấp các tùy chọn điều khiển toàn cục:
\begin{itemize}[leftmargin=1.1cm]
    \item \textbf{Chân trời dự báo (Horizon) \& Chiến lược đa bước:} Chọn $H \in \{1, 5, 7\}$. Khi $H > 1$, người dùng chuyển đổi giữa \textit{Direct Multi-Output} (xuất thẳng $H$ bước) và \textit{Recursive Cuốn chiếu} (4 phiên cũ + 1 phiên mới lặp $H$ lần).
    \item \textbf{Nhánh đánh giá \& Mô hình đối đầu:} Chọn gói checkpoint từ \textit{Single-Split 70/15/15}, \textit{Expanding Window CV (TH1/TH2)} hoặc \textit{Rolling Window CV (TH1/TH2)}; bật/tắt đồng thời tối đa bốn mô hình (\texttt{Linear Regression}, \texttt{ARIMA(5,1,0)}, \texttt{LSTM}, \texttt{1D-CNN}).
    \item \textbf{Hiển thị biểu đồ \& Thông số Snapshot:} Chuyển đổi giữa \textit{Nến Nhật (OHLC + Volume)} và \textit{Đường giá (Close)}, bật/tắt đường trung bình \texttt{MA20}/\texttt{MA50}, và theo dõi nhanh số phiên dữ liệu Snapshot cùng bốn đặc trưng dừng $I(0)$.
\end{itemize}

\subsubsection*{2. Tab 1 -- Dự Báo Thực Tế \& Nến Nhật (Live CTR.VN)}
Phân hệ này phục vụ theo dõi thị trường thời gian thực và suy luận cho $H$ phiên kế tiếp qua ba bước thao tác:
\begin{enumerate}[leftmargin=1.1cm]
    \item \textbf{Đồng bộ dữ liệu \& KPI thị trường (Hình~\ref{fig:app-tab1-overview}):} Nhấn \textit{Làm mới ngay từ Yahoo Finance API} để kéo dữ liệu mới nhất (cache 15 phút, tự lọc ngày nghỉ \texttt{Volume=0} và bổ sung nến \texttt{1h} khi feed ngày trễ). Hệ thống hiển thị 4 chỉ số KPI (Đóng cửa gần nhất, Biên độ ngày, Đỉnh/Đáy 52 tuần, Khối lượng) và 5 phiên đóng cửa thực tế gần nhất ($t-4 \dots t$).
    \item \textbf{Biểu đồ Nến Nhật \& Biên độ HOSE (Hình~\ref{fig:app-tab1-forecast-chart}):} Chọn khung thời gian (\textit{3 tháng}, \textit{6 tháng}, \textit{1 năm} hoặc \textit{Toàn cảnh 5 năm} kèm \textit{Rangeslider}) để đối chiếu quỹ đạo dự báo $H$ phiên tới cùng hai đường giới hạn trần/sàn $\pm 7\%$ trên sàn HOSE.
    \item \textbf{Giả lập What-If, Bảng dự báo \& Dữ liệu thô (Hình~\ref{fig:app-tab1-whatif}--\ref{fig:app-tab1-tables}):} Tích chọn \textit{Bật chế độ giả lập What-If} để nhập tay 5 mức giá giả định và quan sát mô hình tính toán lại tức thì. Bên dưới biểu đồ là \textit{Bảng dự báo chi tiết $H$ phiên kế tiếp} (kèm \% biến động so với phiên $t$), \textit{Bảng đo thời gian lan truyền (ms) \& tài nguyên mô hình} và mục mở rộng \textit{Bảng dữ liệu thô OHLCV}.
\end{enumerate}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_overview.png}}
\caption{Giao diện tổng quan StockVision (\texttt{app.py}): Thanh cấu hình Sidebar bên trái, dải KPI thị trường và 5 phiên đóng cửa thực tế trên Tab 1.}
\label{fig:app-tab1-overview}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_forecast_chart.png}}
\caption{Tab 1 -- Biểu đồ Nến Nhật tương tác Plotly (\texttt{Candlestick + Volume + MA20}) kèm quỹ đạo dự báo 4 mô hình và biên độ trần/sàn HOSE $\pm 7\%$.}
\label{fig:app-tab1-forecast-chart}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_whatif.png}}
\caption{Tab 1 -- Chế độ giả lập kịch bản \textit{What-If} cho phép điều chỉnh trực tiếp 5 mức giá đóng cửa đầu vào và cập nhật đường dự báo tức thời.}
\label{fig:app-tab1-whatif}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_tables.png}}
\caption{Tab 1 -- Bảng dự báo chi tiết $H$ phiên kế tiếp, bảng đo độ trễ suy luận trực tiếp (ms), tài nguyên checkpoint và bảng dữ liệu thô OHLCV.}
\label{fig:app-tab1-tables}
\end{figure}

\subsubsection*{3. Tab 2 -- Kiểm Định Lịch Sử (Backtest Holdout Test)}
Phân hệ kiểm chứng lại độ chính xác của các checkpoint trên 187 phiên Holdout Test niêm phong (Hình~\ref{fig:app-tab2-chart}--\ref{fig:app-tab2-tables}):
\begin{itemize}[leftmargin=1.1cm]
    \item Kéo thanh trượt \textit{Chọn chỉ số phiên Origin (t)} để đặt ngày gốc kiểm định; biểu đồ hiển thị nến lịch sử trước $t$, nến thực tế tương lai (\textit{Out-of-Sample}) và đường dự báo của các mô hình đã chọn.
    \item Theo dõi hai bảng đối chiếu song song gồm \textit{Cửa sổ $L=5$ \& 4 đặc trưng dừng $I(0)$} (\texttt{log\_return}, \texttt{intraday\_spread}, \texttt{volume\_ratio}, \texttt{trend\_dist\_ma20}) và \textit{Chi tiết Dự báo vs Thực tế tại Origin} (kèm sai số VND từng bước $t+1 \dots t+H$), cùng bảng \textit{Hiệu năng toàn tập Holdout Test} và \textit{Độ trễ suy luận trực tiếp}.
\end{itemize}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab2_backtest_chart.png}}
\caption{Tab 2 -- Kiểm định lịch sử (Backtest) trên tập Holdout Test niêm phong với thanh trượt chọn ngày Origin và đối chiếu quỹ đạo thực tế.}
\label{fig:app-tab2-chart}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab2_backtest_tables.png}}
\caption{Tab 2 -- Bảng 4 đặc trưng dừng $I(0)$ trên cửa sổ $L=5$, bảng sai số từng bước tại Origin và tổng hợp hiệu năng Holdout Test.}
\label{fig:app-tab2-tables}
\end{figure}

\subsubsection*{4. Tab 3 -- Bảng Hiệu Năng, Tài Nguyên \& EDA}
Phân hệ tra cứu toàn bộ kết quả thực nghiệm đã công bố mà không cần mở lại các notebook (Hình~\ref{fig:app-tab3-tables}--\ref{fig:app-tab3-eda}):
\begin{itemize}[leftmargin=1.1cm]
    \item Chọn một trong 7 bảng số liệu thực đo qua nút radio (\textit{H=1 Single-Split}, \textit{Expanding Window CV}, \textit{Fixed Rolling Window CV}, \textit{Đa bước H=5 và H=7}, \textit{Đối chiếu Direct vs Recursive}, \textit{Lan truyền sai số MAE từng bước}, và \textit{Benchmark Thời gian \& Tài nguyên}).
    \item Chọn một trong 16 biểu đồ trong danh mục \textit{Trực quan hóa EDA, Đặc trưng rút gọn \& Đánh giá mô hình} để xem ảnh độ phân giải gốc.
\end{itemize}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab3_tables.png}}
\caption{Tab 3 -- Tra cứu 7 bảng số liệu thực đo công bố trên \texttt{CTR.VN} ($L=5$).}
\label{fig:app-tab3-tables}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab3_eda_plots.png}}
\caption{Tab 3 -- Danh mục 16 biểu đồ trực quan hóa EDA, đặc trưng $I(0)$ và đánh giá mô hình tích hợp sẵn.}
\label{fig:app-tab3-eda}
\end{figure}

Song song với thực nghiệm, toàn bộ mã nguồn lõi từ tầng \texttt{L0} đến \texttt{L4} được bao phủ bởi bộ kiểm thử tự động \textbf{PyTest} (\texttt{tests/}, 97 kịch bản kiểm thử đơn vị và tích hợp) nhằm kiểm tra hợp đồng hình dạng tensor (\texttt{ShapeError}), khóa ranh giới chống rò rỉ (\texttt{LeakageError}), tính đúng đắn của công thức khôi phục giá VND và độ khớp của năm chỉ số đánh giá.

% ------------------------------------------
% CHUONG 5: THAO LUAN, GIOI HAN & KET LUAN
% ------------------------------------------
\section{Thảo Luận Chuyên Sâu, Giới Hạn và Kết Luận}

\subsection{Tổng hợp câu trả lời cho ba câu hỏi nghiên cứu}
\begin{itemize}[leftmargin=1.2cm]
    \item \textbf{Về câu hỏi 1 (Học sâu so với Baseline theo chân trời):} Trên dữ liệu tài chính nhiễu cao với cửa sổ ngắn $L = 5$, các mô hình tuyến tính và thống kê cổ điển (\texttt{Linear Regression}, \texttt{ARIMA(5,1,0)}) giữ lợi thế ở bài toán đơn bước $H = 1$ và trung hạn $H = 5$ về sai số điểm. Tuy nhiên, khi kéo dài chân trời lên $H = 7$, \textbf{LSTM} vượt lên đứng đầu toàn diện cả RMSE ($2.393{,}25\text{ VND}$), MAE ($1.707{,}14\text{ VND}$), MAPE ($2{,}34\%$) và $R^2$ ($0{,}665$), chứng minh khả năng nắm bắt cấu trúc phi tuyến dài hạn tốt hơn hồi quy tuyến tính.
    \item \textbf{Về câu hỏi 2 (Biểu diễn đầu vào và tính dừng):} Chuyển đổi sang không gian dừng $I(0)$ (\texttt{1F log\_return}) là điều kiện tiên quyết để mạng học sâu không bị sụp đổ bởi \textit{Out-of-Distribution Shift}. Cần phân biệt rõ giữa hai thước đo: hệ số $R^2 > 0{,}92$ trên mức giá tại $H = 1$ chủ yếu phản ánh tính liên tục của chuỗi giá, trong khi \textit{Directional Accuracy} mới bộc lộ độ khó thực sự của việc dự đoán chiều tăng/giảm ($34{,}22\%$--$48{,}66\%$ ở $H = 1$ và $39{,}86\%$--$53{,}67\%$ ở $H = 7$).
    \item \textbf{Về câu hỏi 3 (CV, Chiến lược đa bước và Tài nguyên):} Kết hợp \textit{Fixed Rolling CV} với kế thừa trọng số \textit{Warm Start (TH2)} giúp giảm $8{,}5\%$--$11{,}5\%$ MAE cho mô hình học sâu khi thị trường đổi pha. Với cửa sổ $L = 5$, phương án \textbf{Direct Multi-Output} trên \textbf{LSTM} là lựa chọn an toàn nhất cho chân trời $H = 7$, vừa đạt độ chính xác cao nhất, vừa cho độ trễ chỉ $0{,}255\text{ ms}$ và dung lượng tệp $55{,}90\text{ KB}$ trên CPU.
\end{itemize}

\subsection{Giới hạn nghiên cứu và hướng phát triển}
Báo cáo ghi nhận trung thực bốn giới hạn của thực nghiệm hiện tại: (i) phạm vi dữ liệu giới hạn ở một mã cổ phiếu đơn lẻ (\texttt{CTR.VN}, 1.238 phiên) nên kết quả nhạy cảm với đặc thù thanh khoản và các nhịp thị trường giai đoạn 2022--2026; (ii) cửa sổ $L = 5$ được cố định theo thiết kế để bảo đảm so sánh công bằng nhưng lại giới hạn số điểm \texttt{log\_return} còn 4 bước, gây bất lợi cho phép gộp \texttt{MaxPool1d(2)} của \texttt{1D-CNN} khi lặp \textit{Recursive}; (iii) thí nghiệm đối chứng đầu vào \texttt{1F / 4F / Close} chạy hậu kiểm trên Holdout Test nên không được xem là bằng chứng chọn đặc trưng độc lập; và (iv) tỷ lệ đúng hướng DA quanh ngưỡng $50\%$ ở nhiều cấu hình cho thấy mô hình chưa đủ điều kiện sử dụng làm tín hiệu giao dịch tự động độc lập nếu thiếu quản trị rủi ro.

Trong giai đoạn tiếp theo, hệ thống có thể mở rộng theo ba hướng: kiểm định đa mã trên rổ cổ phiếu VN30/HOSE, mở rộng không gian cửa sổ nhìn lại $L \in \{10, 20, 30\}$ kết hợp tuyển chọn đặc trưng hoàn toàn trên Validation trước khi chấm một tập Holdout mới, và tích hợp thêm biến vĩ mô hoặc dòng tiền khối ngoại có độ trễ chuẩn hóa.

\subsection{Kết luận}
Hệ thống \textbf{StockVision} đã hoàn thiện đầy đủ quy trình nghiên cứu thực nghiệm khép kín cho bài toán dự báo giá cổ phiếu \texttt{CTR.VN} với kỷ luật chống rò rỉ dữ liệu nghiêm ngặt. Các kết quả thực đo cho thấy \textbf{ARIMA(5,1,0)} và \textbf{Linear Regression} là lựa chọn mạnh ở $H = 1$ và $H = 5$, trong khi \textbf{LSTM Direct} trên không gian \texttt{log\_return} $I(0)$ là ứng viên tối ưu nhất ở $H = 7$ cả về độ chính xác mức giá ($R^2 = 0{,}665$), tốc độ phản hồi thời gian thực ($0{,}255\text{ ms}$) lẫn dung lượng lưu trữ gọn nhẹ ($55{,}90\text{ KB}$).

% ------------------------------------------
% TAI LIEU THAM KHAO (IEEE)
% ------------------------------------------
\newpage
\section*{TÀI LIỆU THAM KHẢO}
\addcontentsline{toc}{section}{Tài Liệu Tham Khảo}
\begin{enumerate}[label={[\arabic*]}, leftmargin=1.2cm]
    \item S. Hochreiter and J. Schmidhuber, ``Long Short-Term Memory,'' \textit{Neural Computation}, vol. 9, no. 8, pp. 1735--1780, Nov. 1997.
    \item G. E. P. Box, G. M. Jenkins, G. C. Reinsel, and G. M. Ljung, \textit{Time Series Analysis: Forecasting and Control}, 5th ed. Hoboken, NJ: John Wiley \& Sons, 2015.
    \item S. Bai, J. Z. Kolter, and V. Koltun, ``An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling,'' \textit{arXiv preprint arXiv:1803.01271}, 2018.
    \item A. Paszke et al., ``PyTorch: An Imperative Style, High-Performance Deep Learning Library,'' in \textit{Advances in Neural Information Processing Systems (NeurIPS)}, vol. 32, pp. 8024--8035, 2019.
    \item S. Seabold and J. Perktold, ``Statsmodels: Econometric and Statistical Modeling with Python,'' in \textit{Proc. 9th Python in Science Conference (SciPy)}, pp. 92--96, 2010.
    \item Sở Giao dịch Chứng khoán TP. Hồ Chí Minh (HOSE), \textit{Quy chế giao dịch chứng khoán tại Sở Giao dịch Chứng khoán TP.HCM (Biên độ dao động giá $\pm 7\%$ và chu kỳ thanh toán)}, 2024.
\end{enumerate}

% ------------------------------------------
% PHU LUC: CAU HINH TAI LAP & QUY TRINH BIEN DICH (THEO MAU DL_REPORT)
% ------------------------------------------
\newpage
\appendix
\section*{Phụ Lục: Cấu Hình Tái Lập Thực Nghiệm Và Quy Trình Biên Dịch}
\addcontentsline{toc}{section}{Phụ Lục: Cấu Hình Tái Lập Thực Nghiệm Và Quy Trình Biên Dịch}

Để tái lập trọn vẹn các lượt chạy thực nghiệm trên cổ phiếu \texttt{CTR.VN} cho cả bài toán đơn bước ($H = 1$) lẫn phần mở rộng đa bước ($H \in \{5, 7\}$) trong hệ thống \textbf{StockVision}, người kiểm thử sử dụng bộ tham số cố định tại tệp \texttt{config/default\_config.yaml} bên dưới và thực thi lần lượt các kịch bản kiểm thử, đối chứng và biên dịch báo cáo XeLaTeX.

\begin{lstlisting}[language=Python, caption={Trích đoạn cấu hình chuẩn tái lập thực nghiệm CTR.VN (config/default\_config.yaml).}]
# --- config/default_config.yaml ---
data:
  ticker: "CTR.VN"
  period: "5y"
  interval: "1d"
  target_col: "Close"
  lookback: 5
  horizons: [1, 5, 7]
  split_ratios: [0.70, 0.15, 0.15]   # Train=866, Val=185, Test=187

training:
  batch_size: 32
  epochs: 20
  learning_rate: 0.005
  warm_epochs: 12
  warm_learning_rate: 0.002
  random_seed: 42
  weight_decay: 0.0001
  max_grad_norm: 1.0

models:
  arima: {order: [5, 1, 0]}
  lstm:  {input_dim: 1, hidden_dim: 32, num_layers: 2, dropout: 0.1}
  cnn:   {input_dim: 1, channels: 32, kernel_size: 3, dropout: 0.1}
\end{lstlisting}

\textbf{Lệnh chạy kiểm thử, khởi chạy ứng dụng và kết xuất tài liệu:}
\begin{itemize}[leftmargin=1.2cm]
    \item Kiểm thử tự động toàn hệ thống (\texttt{L0--L4}): \texttt{pytest -q} (\textbf{97/97 passed}, 4 cảnh báo \texttt{FutureWarning} từ \texttt{statsmodels.adfuller}).
    \item Tái lập thí nghiệm đơn bước, đa bước, đối chứng và benchmark: chạy các script trong \texttt{scripts/} (\texttt{run\_pure\_h1\_experiments.py}, \texttt{run\_pure\_multistep\_experiments.py}, \texttt{run\_recursive\_vs\_direct.py}, \texttt{run\_input\_ablation.py}, \texttt{run\_benchmark\_resources.py}).
    \item Khởi chạy giao diện Web tương tác nạp checkpoint thật: \texttt{streamlit run app.py}.
    \item Sinh tệp LaTeX và biên dịch PDF bằng XeLaTeX tự động xử lý ký tự gạch dưới: \texttt{python report/final\_submission/compile\_report.py --clean}.
\end{itemize}

\begin{table}[H]
\centering
\caption{Danh mục các tệp CSV và JSON nguồn tại \texttt{outputs/published/}.}
\label{tab:appendix-catalog}
\small
\begin{tabularx}{\textwidth}{L{6.8cm}Y}
\toprule
\textbf{Tệp nguồn} & \textbf{Vai trò đối chiếu trong báo cáo} \\
\midrule
\code{eda/eda_summary.json} & Thống kê mô tả Train và kiểm định tính dừng ADF. \\
\code{benchmark_environment.json} & Cấu hình phần cứng CPU/RAM và phiên bản thư viện. \\
\code{h1_single_step_results.csv} & Kết quả Holdout Test đơn bước ($H = 1$). \\
\code{h1_cv_expanding_results.csv} & Toàn bộ Fold và Holdout nhánh Expanding ($H = 1$). \\
\code{rolling_cv_th1_th2_results.csv} & Toàn bộ Fold và Holdout nhánh Rolling ($H = 1$). \\
\code{multistep_h5_h7_results.csv} & Kết quả Holdout Test đa bước ($H = 5, 7$). \\
\code{multistep_h5_cv_th1_th2_results.csv} & Toàn bộ Fold CV đa bước tại $H = 5$. \\
\code{multistep_h7_cv_th1_th2_results.csv} & Toàn bộ Fold CV đa bước tại $H = 7$. \\
\code{multistep_direct_vs_recursive.csv} & Đối chiếu Direct Multi-Output và Recursive cuốn chiếu. \\
\code{multistep_step_by_step_metrics.csv} & Diễn biến sai số MAE từng bước $h = 1 \dots 7$. \\
\code{input_ablation_results.csv} & Đối chứng hậu kiểm 3 cấu hình đầu vào (1F / 4F / Close). \\
\code{learning_curves_history.csv} & Lịch sử Train/Val HuberLoss qua 20 epoch tại Fold 3. \\
\code{model_benchmark_resources.csv} & Thông số tham số, độ trễ P50/P95, RAM và dung lượng đĩa. \\
\bottomrule
\end{tabularx}
\end{table}

\end{document}
"""


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    tex_path = out_dir / "report.tex"
    tex_path.write_text(LATEX_CODE, encoding="utf-8")
    print(f"Generated {tex_path} ({len(LATEX_CODE.splitlines())} lines)")


if __name__ == "__main__":
    main()
