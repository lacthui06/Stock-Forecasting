# -*- coding: utf-8 -*-
"""Master LaTeX Report Generator for StockVision (CTR.VN): English Academic Edition."""

from pathlib import Path

LATEX_CODE = r"""\documentclass[12pt,a4paper]{article}
\usepackage{fontspec}
\setmainfont{cmunrm.otf}[
    BoldFont = cmunbx.otf,
    ItalicFont = cmunti.otf,
    BoldItalicFont = cmunbi.otf
]
\setmonofont{cmuntt.otf}
\usepackage[english]{babel}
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
% COLOR PALETTE & HYPERLINK CONFIGURATION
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
% PORTRAIT TABLE CONFIGURATION
% ==========================================
\renewcommand{\arraystretch}{1.28}
\setlength{\tabcolsep}{4.5pt}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcommand{\chdr}[1]{\begin{tabular}[c]{@{}>{\bfseries}c@{}}#1\end{tabular}}
\captionsetup[table]{position=top, labelfont=bf, textfont=normalfont, font=normalsize, skip=6pt}
\captionsetup[figure]{position=bottom, labelfont=bf, textfont=normalfont, font=normalsize, skip=6pt}

% ==========================================
% TOC / LOF / LOT FORMATTING
% ==========================================
\setlength{\cftsecnumwidth}{1.2cm}
\setlength{\cftsubsecnumwidth}{1.5cm}
\renewcommand{\cftfigpresnum}{Figure~}
\renewcommand{\cfttabpresnum}{Table~}
\setlength{\cftfignumwidth}{2.5cm}
\setlength{\cfttabnumwidth}{2.4cm}

\renewcommand{\contentsname}{TABLE OF CONTENTS}
\renewcommand{\listfigurename}{LIST OF FIGURES}
\renewcommand{\listtablename}{LIST OF TABLES}
\renewcommand{\figurename}{Figure}
\renewcommand{\tablename}{Table}

% ==========================================
% SECTION HEADINGS (TITLESEC)
% ==========================================
\titleformat{\section}
  {\normalfont\Large\bfseries\color{darkblue}\centering}{\thesection}{0.8em}{}
\titleformat{\subsection}
  {\normalfont\large\bfseries\color{darkblue}}{\thesubsection}{0.8em}{}
\titleformat{\subsubsection}
  {\normalfont\normalsize\bfseries}{\thesubsubsection}{0.8em}{}

% ==========================================
% DOUBLE TIKZ BORDER ON A4 COVER PAGE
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
% PROJECT METADATA
% ==========================================
\newcommand{\UnivName}{HO CHI MINH CITY UNIVERSITY OF TRANSPORT}
\newcommand{\InstituteName}{INSTITUTE FOR HIGH-QUALITY TRAINING -- FACULTY OF INFORMATION TECHNOLOGY}
\newcommand{\ReportType}{PROJECT REPORT}
\newcommand{\ProjectTitle}{STOCK PRICE FORECASTING}
\newcommand{\SubTitle}{Multi-Step Extension: Forecasting CTR.VN Stock Prices Using LSTM and 1D-CNN ($L = 5$, $H \in \{1, 5, 7\}$)}
\newcommand{\CourseName}{Deep Learning}
\newcommand{\InstructorName}{PhD. Nguyễn Thị Khánh Tiên}
\newcommand{\LocationDate}{Ho Chi Minh City, November 2026}
\newcommand{\code}[1]{\url{#1}}

% ==========================================
% CODE LISTINGS STYLE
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
% 1. TITLE PAGE
% ==========================================
\begin{titlepage}
    \drawuthborder
    \setlength{\parindent}{0pt}
    \centering
    {\fontsize{12.5}{15.5}\bfseries \UnivName \par}
    \makebox[\textwidth][c]{\resizebox{0.96\textwidth}{!}{\bfseries \InstituteName}}\par
    \vspace{0.5cm}

    \includegraphics[width=10.5cm]{uth_logo.png}\par
    \vspace{0.5cm}

    {\fontsize{16}{20}\bfseries \ReportType \par}
    \vspace{0.35cm}

    {\fontsize{20}{24}\bfseries\color{darkblue} \ProjectTitle \par}
    \vspace{0.25cm}

    {\fontsize{12.5}{16.5}\normalfont \SubTitle \par}
    \vspace{0.45cm}

    {\fontsize{12}{15}\normalfont Course: \textbf{\CourseName}\par}
    \vspace{0.35cm}

    {\fontsize{12}{15}\bfseries Instructor: \InstructorName\par}
    \vspace{0.25cm}
    {\fontsize{12}{15}\bfseries Group: Group 10\par}
    \vspace{0.25cm}

    \begingroup
    \renewcommand{\arraystretch}{1.24}
    \fontsize{11}{13.5}\selectfont
    \begin{tabular}{|>{\centering\arraybackslash}p{3.4cm}|p{6.2cm}|>{\centering\arraybackslash}p{2.8cm}|}
        \hline
        \textbf{Student ID} & \centering\textbf{Full Name} & \textbf{Contribution (\%)} \\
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
% 2. FRONT MATTER (ROMAN NUMERALS)
% ==========================================
\newpage
\pagenumbering{roman}
\setcounter{page}{1}

% --- DECLARATION ---
\section*{DECLARATION}
\addcontentsline{toc}{section}{Declaration}

The authors hereby declare that the entire content of this report on ``\ReportType{} -- \ProjectTitle'' (including the \textit{Multi-Step Extension}) is the result of independent research, software architecture design, and empirical implementation conducted by Group 10 under the academic supervision of \InstructorName. All historical market data (\texttt{CTR.VN}), feature transformation formulas, hyperparameter settings, per-epoch training logs, walk-forward cross-validation outputs, and hardware resource benchmarks reported herein are extracted directly from verified logs and artifacts under \texttt{outputs/published/}, without any fabrication or unauthorized alteration.

All references, open-source libraries, and third-party data sources are properly cited in the bibliography. The group bears full responsibility to the instructor and the University for the authenticity of the source code and scientific findings presented in this report.

\vspace{1.2cm}
\begin{flushright}
    \textit{\LocationDate}\\[0.25cm]
    On behalf of Group 10\\[1.4cm]
    \textit{Thái Anh Lạc}
\end{flushright}

% --- ACKNOWLEDGMENTS ---
\newpage
\section*{ACKNOWLEDGMENTS}
\addcontentsline{toc}{section}{Acknowledgments}

First and foremost, Group 10 would like to express our sincere gratitude to \InstructorName{} for her dedicated teaching, guidance on recurrent and one-dimensional convolutional neural networks, and emphasis on rigorous anti-leakage discipline in financial time-series forecasting throughout the \CourseName{} course.

We also extend our appreciation to the faculty members of the \InstituteName{} at \UnivName{} for providing the academic resources and research environment that enabled us to complete this end-to-end pipeline—from exploratory data analysis and feature engineering to comparative model training and interactive Streamlit deployment.

Finally, we thank our families, peers, and team members for their continuous support and constructive reviews during experimentation. Despite thorough cross-checking and automated testing, certain limitations remain due to single-ticker market dynamics and inherent financial noise. We welcome all feedback to further refine the system.

\vspace{1.2cm}
\begin{flushright}
    \textit{\LocationDate}\\[0.25cm]
    Group 10\\[1.4cm]
    \textit{Thái Anh Lạc and Team Members}
\end{flushright}

% --- ABSTRACT ---
\newpage
\section*{ABSTRACT}
\addcontentsline{toc}{section}{Abstract}

This report presents the design, implementation, and empirical evaluation of StockVision, a forecasting system targeting the daily closing price (\texttt{Close}, in VND) of Viettel Construction Joint Stock Corporation (\texttt{CTR.VN} -- HOSE exchange, daily price band $\pm 7\%$). The benchmark dataset spans \textbf{1,238 trading sessions} from February 23, 2022 to November 20, 2026, strictly partitioned chronologically without shuffling into \textbf{866 Train} (70\%), \textbf{185 Validation} (15\%), and \textbf{187 Holdout Test} (15\%) sessions. With a fixed lookback window of $L = 5$ sessions (one full HOSE trading week), four models—Linear Regression, ARIMA(5,1,0), LSTM (\texttt{LSTMForecaster}, 2 hidden layers, \texttt{hidden\_dim=32}), and 1D-CNN (\texttt{CNN1DForecaster}, \texttt{channels=32}, \texttt{kernel\_size=3})—are benchmarked across three forecasting horizons $H \in \{1, 5, 7\}$.

For input representation, Augmented Dickey--Fuller (ADF) tests on the Train split confirm that raw \texttt{Close} prices are non-stationary $I(1)$ ($p = 0.6510$), whereas first differences and logarithmic returns (\texttt{log\_return}) achieve strong stationarity $I(0)$ ($p < 0.0001$). A $9\times 9$ correlation audit reveals near-perfect multicollinearity among raw \texttt{Open}, \texttt{High}, \texttt{Low}, and \texttt{Close} prices ($r \approx 1.00$), leading to a reduced set of four orthogonal stationary $I(0)$ features ($|r| \le 0.45$). Post-hoc ablation comparing \texttt{1F log\_return} (\texttt{input\_dim=1}), \texttt{4F} (\texttt{input\_dim=4}), and \texttt{MinMaxScaler}-normalized raw \texttt{Close} demonstrates that \texttt{1F log\_return} remains the most stable across horizons, whereas raw \texttt{Close} collapses to $R^2 = -0.182$ at $H = 7$ for LSTM due to out-of-distribution (OOD) shift.

Empirical results on the 187-session Holdout Test show that deep learning does not uniformly dominate all horizons; instead, its advantage emerges as the forecast horizon lengthens. At single-step $H = 1$, Linear Regression achieves the best \textbf{RMSE (1,204.71 VND)} and \textbf{$R^2$ (0.928)}, ARIMA(5,1,0) attains the lowest \textbf{MAE (854.10 VND)}, and LSTM leads in Directional Accuracy (\textbf{DA = 48.66\%}). At medium-term $H = 5$, ARIMA(5,1,0) retains the lowest point error (\textbf{MAE = 1,531.34 VND}, \textbf{$R^2 = 0.755$}). At $H = 7$, however, LSTM leads across all four price-error metrics (\textbf{RMSE = 2,393.25 VND}, \textbf{MAE = 1,707.14 VND}, \textbf{MAPE = 2.34\%}, \textbf{$R^2 = 0.665$}), while 1D-CNN achieves the highest DA (\textbf{53.67\%}).

Under walk-forward cross-validation, weight inheritance (TH2 Warm Start) on Fixed Rolling Window CV (600-session window) reduces LSTM Holdout MAE by \textbf{11.5\%} (from 1,003.28 to \textbf{887.94 VND}, $R^2 = 0.925$) and 1D-CNN MAE by \textbf{8.5\%} (to \textbf{903.70 VND}, $R^2 = 0.924$). Comparing multi-step strategies, LSTM Recursive achieves MAE $= 1,527.14\text{ VND}$ and \textbf{DA = 57.16\%} at $H = 5$, whereas Direct Multi-Output is substantially more stable at $H = 7$, avoiding the error explosion observed in 1D-CNN Recursive (MAE rising to 2,532.85 VND, $R^2 = 0.408$). On a 20-thread CPU, LSTM requires only \textbf{0.255 ms} per query ($H = 7$) with a \textbf{55.90 KB} checkpoint—roughly $8.8\times$ faster and over $100\times$ smaller than ARIMA(5,1,0) (2.236 ms, 5,644.77 KB)—satisfying real-time responsiveness for the Streamlit web app (\texttt{app.py}).

% --- TOC, ABBREVIATIONS, LOT, LOF ---
\newpage
\tableofcontents

\newpage
\section*{LIST OF ABBREVIATIONS}
\addcontentsline{toc}{section}{List of Abbreviations}
\begin{table}[H]
\centering
\caption{Terms and abbreviations used throughout the report.}
\label{tab:abbreviations}
\normalsize
\begin{tabularx}{\textwidth}{L{3.6cm}Y}
\toprule
\textbf{Abbreviation} & \textbf{Full Term and Definition} \\
\midrule
ADF & Augmented Dickey--Fuller (unit root / stationarity test) \\
ARIMA & Autoregressive Integrated Moving Average \\
CNN (1D-CNN) & One-Dimensional Convolutional Neural Network \\
CV & Cross-Validation (Walk-Forward time-series validation) \\
DA & Directional Accuracy (percentage of correct up/down direction predictions) \\
EDA & Exploratory Data Analysis \\
HOSE & Ho Chi Minh City Stock Exchange \\
LSTM & Long Short-Term Memory \\
MA20 & 20-Session Simple Moving Average \\
MAE & Mean Absolute Error (in VND) \\
MAPE & Mean Absolute Percentage Error (\%) \\
OHLCV & Open, High, Low, Close, and Volume \\
OLS & Ordinary Least Squares \\
OOD & Out-of-Distribution (distribution shift outside the training price range) \\
PACF & Partial Autocorrelation Function \\
RMSE & Root Mean Squared Error (in VND) \\
RSS & Resident Set Size (actual physical RAM occupied by the process) \\
TH1 / TH2 & Case 1: Cold Start (fresh initialization) / Case 2: Warm Start (weight inheritance) \\
\bottomrule
\end{tabularx}
\end{table}

\newpage
\listoftables
\newpage
\listoffigures

% ==========================================
% 3. MAIN CONTENT (ARABIC NUMERALS)
% ==========================================
\newpage
\pagenumbering{arabic}
\setcounter{page}{1}

% ------------------------------------------
% CHAPTER 1: PROBLEM STATEMENT & ARCHITECTURE
% ------------------------------------------
\section{Problem Statement, System Architecture, and Execution Roadmap}

\subsection{Problem Context: From Market Reality to Technical Specification}
Financial time-series forecasting on the Vietnamese equity market poses a dual challenge in both statistical modeling and software engineering. The stock of Viettel Construction Joint Stock Corporation (\texttt{CTR.VN}), listed on the HOSE exchange in Vietnamese Dong (VND) with a daily price limit of $\pm 7\%$, exhibits pronounced non-linearity and regime shifts. Across the 1,238 valid trading sessions from February 23, 2022 to November 20, 2026, \texttt{CTR.VN} experienced a strong bull run during 2022--2024 (surpassing 134,000 VND) before entering an extended correction phase throughout 2025--2026.

From a quantitative analytics perspective, practitioners require a fair benchmark comparing classical econometric models against deep neural networks on identical real-world data, while tracking both absolute VND error and online inference latency. However, forecasting pipelines commonly suffer from three critical pitfalls: (i) random shuffling or fitting scalers on the entire dataset, causing future Data Leakage; (ii) feeding raw, nearly collinear \texttt{Open, High, Low, Close} columns ($r \approx 1.00$) directly into neural networks; and (iii) applying \texttt{MinMaxScaler} directly to non-stationary $I(1)$ prices, causing severe degradation when test prices fall outside the training range (Out-of-Distribution Shift).

To address these challenges systematically, StockVision is designed around three core research questions:
\begin{enumerate}
    \item \textit{Horizon-Dependent Performance ($H \in \{1, 5, 7\}$):} Given a fixed lookback window of $L = 5$ trading sessions (one full Monday--Friday HOSE week), do LSTM and 1D-CNN outperform Linear Regression and ARIMA(5,1,0) when moving from single-step ($H = 1$) to multi-step ($H = 5, 7$) forecasting?
    \item \textit{Impact of Input Representation and Stationarity:} How does transforming prices into stationary $I(0)$ logarithmic returns (\texttt{1F log\_return}) compare against feeding four technical features (\texttt{4F}) or raw closing prices (\texttt{Close}) into deep networks?
    \item \textit{Walk-Forward Stability, Multi-Step Strategy, and Compute Cost:} Does a fixed rolling window (Rolling CV) combined with weight inheritance (Warm Start) improve adaptation to regime shifts over Cold Start? Between Direct Multi-Output and Recursive rollout, which strategy achieves the best accuracy--latency trade-off on CPU?
\end{enumerate}

\subsection{Six-Layer Clean Architecture and Standardized Roadmap}
The StockVision codebase follows a six-layer Clean Architecture with unidirectional dependencies: \texttt{utils $\leftarrow$ datasets $\leftarrow$ models $\leftarrow$ training $\leftarrow$ predict}, while \texttt{evaluation} remains decoupled from training logic to ensure unbiased scoring. All baseline experimental parameters are locked in \texttt{config/default\_config.yaml} (\texttt{ticker: CTR.VN}, \texttt{lookback: 5}, \texttt{epochs: 20}, \texttt{lr: 0.005}, \texttt{hidden\_dim: 32}, \texttt{dropout: 0.1}, \texttt{seed: 42}). Table~\ref{tab:roadmap} summarizes the six-stage pipeline.

\begin{table}[H]
\centering
\caption{Six-stage execution roadmap and module allocation in StockVision.}
\label{tab:roadmap}
\small
\begin{tabularx}{\textwidth}{C{0.9cm}L{2.8cm}Y L{4.6cm}}
\toprule
\textbf{Step} & \textbf{Stage} & \textbf{Core Responsibilities \& Constraints} & \textbf{Modules} \\
\midrule
1 & Data Ingestion & Load immutable \texttt{CTR.VN.csv} (1,238 sessions); validate schema, numeric types, and HOSE trading dates. & \code{src/datasets/collection.py}; \code{validation.py} \\
2 & Exploratory Analysis & Inspect distributions, ADF stationarity, 5-day seasonality, and PACF strictly on Train split. & \code{src/datasets/eda.py}; \code{notebooks/01\_eda.ipynb} \\
3 & Features \& Windows & Audit multicollinearity, extract 4 stationary $I(0)$ features, lock split boundaries, and build $L = 5$ windows. & \code{src/datasets/features.py}; \code{windows.py} \\
4 & Modeling & Train 4 model families (LR, ARIMA, LSTM, 1D-CNN) for $H \in \{1, 5, 7\}$ using \texttt{HuberLoss}. & \code{src/models/}; \code{src/training/} \\
5 & Evaluation \& Benchmark & Run Single-Split, Expanding/Rolling CV (TH1/TH2), Direct/Recursive, Ablation, and CPU/RAM profiling. & \code{src/evaluation/}; \code{scripts/} \\
6 & Publishing \& Serving & Register verified checkpoints in \texttt{registry.json}, export CSV/PNG, HTML/PDF reports, and Streamlit app. & \code{outputs/published/}; \code{app.py} \\
\bottomrule
\end{tabularx}
\end{table}

% ------------------------------------------
% CHAPTER 2: DATA, EDA & FEATURE ENGINEERING
% ------------------------------------------
\section{Data, Exploratory Analysis, and Feature Engineering}

\subsection{Chronological Splitting and Anti-Leakage Discipline}
To reflect realistic deployment conditions, the 1,238-session \texttt{CTR.VN} dataset is strictly partitioned in chronological order at a 70\% / 15\% / 15\% ratio without shuffling. The first \textbf{866 sessions} form the Train split for model fitting and statistical estimation (\texttt{scaler}, \texttt{ARIMA}, \texttt{OLS}); the next \textbf{185 sessions} form the Validation split for convergence monitoring and hyperparameter tuning; and the final \textbf{187 sessions} are sealed as the Holdout Test split for out-of-sample evaluation (Table~\ref{tab:splits} and Figure~\ref{fig:split-timeline}). Initial windows in Validation and Holdout Test may draw input lags immediately preceding the split boundary, while target labels remain strictly inside their respective evaluation partitions.

\begin{table}[H]
\centering
\caption{Chronological Single-Split partitioning on CTR.VN.}
\label{tab:splits}
\small
\begin{tabularx}{\textwidth}{L{2.8cm}C{1.8cm}L{4.2cm}Y}
\toprule
\textbf{Partition} & \textbf{Sessions} & \textbf{Date Range} & \textbf{Anti-Leakage Role} \\
\midrule
Train (70\%) & 866 & 2022-02-23 -- 2025-06-18 & Fit model weights and all normalization parameters. \\
Validation (15\%) & 185 & 2025-06-19 -- 2026-03-04 & Monitor convergence and tune hyperparameters leak-free. \\
Holdout Test (15\%) & 187 & 2026-03-05 -- 2026-11-20 & Final independent evaluation on unseen future sessions. \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_split_timeline.png}}
\caption{Chronological 70/15/15 partitioning across 1,238 CTR.VN trading sessions without shuffling.}
\label{fig:split-timeline}
\end{figure}

\subsection{Exploratory Data Analysis (EDA) and Train-Only Stationarity Testing}
All descriptive statistics and hypothesis tests are computed exclusively on the 866-session Train split to avoid leaking future distributional properties. During training, raw \texttt{Close} prices span a wide range from 30,443.95 VND to 134,021.55 VND (mean 74,905.08 VND, standard deviation 24,999.21 VND), with negative kurtosis ($-1.188$) reflecting multi-modal price regimes. Conversely, first-order price differences center near 30.49 VND with a standard deviation of 1,893.80 VND and positive kurtosis ($3.228$), indicating heavy-tailed daily swings (Table~\ref{tab:eda-stats}).

\begin{table}[H]
\centering
\caption{Descriptive statistics and ADF stationarity tests on the 866-session Train split.}
\label{tab:eda-stats}
\small
\begin{tabularx}{\textwidth}{L{4.2cm}R{2.8cm}R{2.8cm}Y}
\toprule
\textbf{Statistic / Test} & \textbf{Raw Close ($I(1)$)} & \textbf{1st Diff ($I(0)$)} & \textbf{Statistical Interpretation} \\
\midrule
Observations ($n$) & 866 & 866 & Sufficient sample size on Train split \\
Mean (VND) & 74,905.08 & 30.49 & Differenced series fluctuates near zero \\
Std. Dev. (VND) & 24,999.21 & 1,893.80 & Session-to-session dispersion \\
Min / Max (VND) & 30,443.95 / 134,021.55 & -- & 4.4$\times$ price span across Train \\
Median (Q25 -- Q75) & 68,206.89 (53,802--102,655) & -- & Mild right skew (Skew $= 0.387$) \\
Kurtosis & $-1.188$ & $3.228$ & Differenced returns exhibit fat tails \\
ADF Statistic ($p$-value) & $-1.252$ ($p = 0.6510$) & $-27.497$ ($p < 0.0001$) & Raw price non-stationary; diff strongly stationary \\
\bottomrule
\end{tabularx}
\end{table}

Figure~\ref{fig:eda-price-logreturn} illustrates \texttt{CTR.VN} closing prices (black) tracking the 20-session moving average \texttt{MA20} (red dashed) through the 2023--2024 rally and the 2025--2026 correction. In the lower panel, logarithmic returns $r_t = \ln(P_t / P_{t-1})$ (blue) oscillate steadily around $0.00$ with $\sigma = 0.0236$, bounded by the $\pm 7\%$ HOSE daily price limits (red dotted lines). The ADF test confirms that raw prices fail to reject the unit-root null hypothesis ($-1.252$, $p = 0.6510 > 0.05$), while first differences achieve $-27.497$ ($p < 0.0001$), establishing strong $I(0)$ stationarity.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_eda_price_ma20_logreturn.png}}
\caption{CTR.VN closing price, MA20, 70/15/15 split boundaries, and stationary $I(0)$ Log-Return bounded by HOSE $\pm 7\%$ limits.}
\label{fig:eda-price-logreturn}
\end{figure}

To establish empirical justification for $L = 5$, Figure~\ref{fig:eda-seasonal-pacf} presents a 5-session seasonal decomposition (last 120 Train sessions) alongside the Partial Autocorrelation Function (PACF) of \texttt{log\_return}. The seasonal component captures a recurring weekly trading rhythm ranging between $-240$ and $+190$ VND. More importantly, PACF spikes appear primarily at short lags (\textit{Lag 1}) and fall cleanly within the 95\% confidence band (gray region) beyond $L = 5$ (red dashed line). Fixing $L = 5$ therefore preserves recent weekly momentum without ingesting distant, noisy lags.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_eda_seasonal_pacf.png}}
\caption{Five-session weekly seasonal component (top) and Log-Return PACF (bottom) supporting $L = 5$.}
\label{fig:eda-seasonal-pacf}
\end{figure}

Rolling volatility (20-session and 60-session windows) and full series decomposition on the Train split (Figures~\ref{fig:eda-volatility} and~\ref{fig:eda-decomposition}) further reveal pronounced volatility clustering during sharp trend reversals in mid-2022 and early 2024, motivating multi-fold walk-forward evaluation rather than relying solely on a single split.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_rolling_volatility.png}}
\caption{20-session and 60-session rolling volatility on the Train split showing volatility clustering.}
\label{fig:eda-volatility}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_decomposition.png}}
\caption{Additive decomposition of Train closing prices into trend, 5-session seasonal, and residual components.}
\label{fig:eda-decomposition}
\end{figure}

\subsection{Multicollinearity Audit, Feature Reduction, and Tensor Contracts}
Feeding all five raw \texttt{OHLCV} columns into a neural network introduces severe redundancy. The unified $9 \times 9$ correlation heatmap in Figure~\ref{fig:corr-heatmap} exposes near-perfect pairwise correlation among \texttt{Open}, \texttt{High}, \texttt{Low}, and \texttt{Close} ($r \approx 0.997$--$0.999$). After pruning redundant technical indicators (\texttt{intraday\_body} with $r \approx 0.83$--$0.85$ against \texttt{log\_return}; \texttt{rsi\_14\_norm} with $r \approx 0.86$ against \texttt{trend\_dist\_ma20}), \texttt{src/datasets/features.py} retains four orthogonal stationary $I(0)$ features ($|r| \le 0.45$), defined in Table~\ref{tab:features} and plotted in Figure~\ref{fig:feat-dynamics}.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.94\textwidth]{ctr_ohlcv_correlation_heatmap.png}}
\caption{Unified $9\times 9$ correlation matrix between raw OHLCV (collinearity $\approx 1.00$) and the 4 reduced $I(0)$ features ($|r| \le 0.45$).}
\label{fig:corr-heatmap}
\end{figure}

\begin{table}[H]
\centering
\caption{Mathematical definitions and quantitative interpretation of the 4 reduced $I(0)$ features.}
\label{tab:features}
\small
\begin{tabularx}{\textwidth}{L{3.2cm}L{6.2cm}Y}
\toprule
\textbf{Feature} & \textbf{Formula} & \textbf{Financial \& Statistical Meaning} \\
\midrule
\texttt{log\_return} & $r_t = \ln(\text{Close}_t / \text{Close}_{t-1})$ & Continuous daily return; stationary $I(0)$ and symmetric. \\
\texttt{intraday\_spread} & $(\text{High}_t - \text{Low}_t) / \text{Close}_t$ & Normalized intraday trading range relative to closing price. \\
\texttt{volume\_ratio} & $\ln(\text{Volume}_t / \text{MA}_{20}(\text{Volume}_t))$ & Relative liquidity surge versus 20-session baseline. \\
\texttt{trend\_dist\_ma20} & $(\text{Close}_t - \text{MA}_{20}(\text{Close}_t)) / \text{MA}_{20}(\text{Close}_t)$ & Normalized price deviation from short-term trend. \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_feat_dynamics_4metrics.png}}
\caption{Time-series dynamics of the 4 reduced stationary $I(0)$ features on CTR.VN.}
\label{fig:feat-dynamics}
\end{figure}

From each fixed $L = 5$ closing-price window $[P_{t-4}, P_{t-3}, P_{t-2}, P_{t-1}, P_t]$, input/output tensor contracts are standardized as illustrated in Figure~\ref{fig:window-diagram}:
\begin{itemize}[leftmargin=1.2cm]
    \item \textit{Linear Regression:} Takes a normalized 5-price vector of shape $(B, 5)$ and outputs an $H$-step vector $(B, H)$.
    \item \textit{ARIMA(5,1,0):} Operates on the 1D \texttt{Close} series, applying internal first-order differencing and Kalman filtering.
    \item \textit{LSTM \& 1D-CNN (Official \texttt{1F log\_return} branch):} Extracts 4 consecutive log-returns $[r_{t-3}, r_{t-2}, r_{t-1}, r_t]$ into a tensor of shape $(B, 4, 1)$. The network predicts cumulative log-returns $\hat{r}_{t+h}$ for $h \in \{1 \dots H\}$ and reconstructs VND prices causally via:
    \begin{equation}
        \hat{P}_{t+h} = P_t \cdot \exp(\hat{r}_{t+h})
    \end{equation}
\end{itemize}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{eda_sliding_window_diagram.png}}
\caption{Mapping from a fixed $L = 5$ sliding window to forecast horizons $H \in \{1, 5, 7\}$.}
\label{fig:window-diagram}
\end{figure}

% ------------------------------------------
% CHAPTER 3: MODELING, INPUT SELECTION & H=1
% ------------------------------------------
\section{Modeling, Input Representation Selection, and Single-Step Experiments ($H = 1$)}

\subsection{Input Representation Selection and Post-Hoc Ablation}
Before benchmarking the four model families, a critical modeling decision is selecting which feature representation from Chapter 2 enters the deep neural networks. Script \texttt{scripts/run\_input\_ablation.py} compares three input configurations for LSTM and 1D-CNN: (1) \texttt{1F log\_return} (\texttt{input\_dim=1}), (2) the full \texttt{4F I(0)} set (\texttt{input\_dim=4}), and (3) \texttt{MinMaxScaler}-normalized raw \texttt{Close} (\texttt{input\_dim=1}).

As shown in Figure~\ref{fig:ablation} and Table~\ref{tab:appendix-ablation}, at $H = 1$ the \texttt{4F} configuration achieves a marginal gain (LSTM $R^2 = 0.928$ vs. $0.925$). However, as the horizon extends to $H = 5$ and $H = 7$, \texttt{1F log\_return} proves the most resilient (\textbf{$R^2 = 0.757$} and \textbf{$0.662$}), whereas \texttt{4F} suffers from short-term liquidity noise, dropping LSTM $R^2$ to $0.428$ at $H = 7$. Most notably, raw \texttt{Close} collapses completely on LSTM at $H = 7$ (\textbf{$R^2 = -0.182$}, MAE $= 3,927.48\text{ VND}$) due to Out-of-Distribution Shift as test prices drop below the training range. Methodologically, because this ablation runs post-hoc on Holdout Test rather than Validation, it serves as explanatory verification of the \texttt{1F log\_return} design rather than an independent feature-selection criterion.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_input_ablation_comparison.png}}
\caption{Post-hoc Holdout $R^2$ comparison across three input representations: 1F log\_return (green), 4F $I(0)$ (blue), and raw Close (red).}
\label{fig:ablation}
\end{figure}

\begin{table}[H]
\centering
\caption{Full post-hoc Holdout Test results across three input representations.}
\label{tab:appendix-ablation}
\footnotesize
\begin{tabularx}{\textwidth}{C{0.9cm}Y L{1.5cm} R{1.6cm} R{1.6cm} C{1.1cm} C{1.2cm} C{1.3cm}}
\toprule
\textbf{H} & \textbf{Input Configuration} & \textbf{Model} & \chdr{RMSE\\(VND)} & \chdr{MAE\\(VND)} & \chdr{MAPE\\(\%)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
1 & 1F: \texttt{log\_return} (\texttt{dim=1}) & LSTM & 1,230.70 & 892.85 & 1.22 & 0.925 & 48.66\% \\
1 & 1F: \texttt{log\_return} (\texttt{dim=1}) & 1D-CNN & 1,360.01 & 1,052.46 & 1.45 & 0.908 & 37.43\% \\
1 & 4F: 4 $I(0)$ Features (\texttt{dim=4}) & LSTM & \textbf{1,200.76} & \textbf{860.29} & \textbf{1.18} & \textbf{0.928} & 47.59\% \\
1 & 4F: 4 $I(0)$ Features (\texttt{dim=4}) & 1D-CNN & 1,287.58 & 940.49 & 1.29 & 0.918 & 42.78\% \\
1 & 1F: Raw \texttt{Close} (\texttt{MinMax}) & LSTM & 1,943.85 & 1,377.79 & 1.88 & 0.812 & 48.13\% \\
1 & 1F: Raw \texttt{Close} (\texttt{MinMax}) & 1D-CNN & 2,139.29 & 1,782.96 & 2.42 & 0.772 & 40.64\% \\
\midrule
5 & 1F: \texttt{log\_return} (\texttt{dim=1}) & LSTM & \textbf{2,088.33} & \textbf{1,504.64} & \textbf{2.07} & \textbf{0.757} & 50.38\% \\
5 & 1F: \texttt{log\_return} (\texttt{dim=1}) & 1D-CNN & 2,207.80 & 1,668.64 & 2.30 & 0.729 & 38.14\% \\
5 & 4F: 4 $I(0)$ Features (\texttt{dim=4}) & LSTM & 2,498.24 & 1,854.25 & 2.55 & 0.653 & 43.93\% \\
5 & 4F: 4 $I(0)$ Features (\texttt{dim=4}) & 1D-CNN & 2,205.10 & 1,653.77 & 2.28 & 0.729 & 43.83\% \\
5 & 1F: Raw \texttt{Close} (\texttt{MinMax}) & LSTM & 3,481.45 & 2,935.23 & 4.08 & 0.325 & 36.61\% \\
5 & 1F: Raw \texttt{Close} (\texttt{MinMax}) & 1D-CNN & 2,221.68 & 1,636.75 & 2.27 & 0.725 & 49.73\% \\
\midrule
7 & 1F: \texttt{log\_return} (\texttt{dim=1}) & LSTM & \textbf{2,401.98} & 1,729.46 & 2.38 & \textbf{0.662} & 51.30\% \\
7 & 1F: \texttt{log\_return} (\texttt{dim=1}) & 1D-CNN & 2,430.69 & \textbf{1,712.44} & \textbf{2.34} & 0.654 & \textbf{56.91\%} \\
7 & 4F: 4 $I(0)$ Features (\texttt{dim=4}) & LSTM & 3,127.93 & 2,343.49 & 3.23 & 0.428 & 37.02\% \\
7 & 4F: 4 $I(0)$ Features (\texttt{dim=4}) & 1D-CNN & 2,603.77 & 1,815.15 & 2.48 & 0.603 & 52.57\% \\
7 & 1F: Raw \texttt{Close} (\texttt{MinMax}) & LSTM & 4,495.48 & 3,927.48 & 5.44 & $-0.182$ & 37.41\% \\
7 & 1F: Raw \texttt{Close} (\texttt{MinMax}) & 1D-CNN & 2,797.43 & 2,098.84 & 2.85 & 0.542 & 54.62\% \\
\bottomrule
\end{tabularx}
\end{table}

\subsection{Four Competing Model Architectures and Objective Function}
StockVision benchmarks four models spanning classical econometrics and deep learning on identical data splits and VND evaluation metrics:
\begin{enumerate}
    \item \textit{Linear Regression (OLS):} Multi-output linear model solving the closed-form normal equation $\hat{\mathbf{W}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{Y}$ over 5 lagged prices, serving as a fast, low-variance baseline.
    \item \textit{ARIMA(5,1,0):} Autoregressive model ($p = 5$, differencing $d = 1$) fitted via maximum likelihood estimation (MLE) on Train. On Holdout Test, it updates its Kalman state causally via \texttt{append(refit=False)} without re-estimating future parameters.
    \item \textit{LSTMForecaster:} Two-layer recurrent network (\texttt{hidden\_dim=32}, \texttt{dropout=0.1}) processing $(B, 4, 1)$ sequences and projecting the final hidden state through \texttt{Linear(32, H)}:
    \begin{align}
        f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f), \quad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i), \\
        c_t &= f_t \odot c_{t-1} + i_t \odot \tanh(W_c [h_{t-1}, x_t] + b_c), \\
        o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o), \quad h_t = o_t \odot \tanh(c_t).
    \end{align}
    \item \textit{CNN1DForecaster:} Transposes inputs to $(B, 1, 4)$ through two local feature blocks: \texttt{Conv1d(1, 32, k=3, pad=1) $\rightarrow$ BatchNorm1d $\rightarrow$ ReLU $\rightarrow$ MaxPool1d(2)} and \texttt{Conv1d(32, 16, k=3, pad=1) $\rightarrow$ BatchNorm1d $\rightarrow$ ReLU}, followed by \texttt{AdaptiveAvgPool1d(1)}, \texttt{Dropout(0.1)}, and \texttt{Linear(16, H)}.
\end{enumerate}

To dampen extreme shocks from $\pm 7\%$ limit-up/limit-down sessions, both deep models minimize \texttt{HuberLoss} ($\delta = 1.0$) with Adam (\texttt{lr=0.005}, \texttt{epochs=20}, \texttt{batch\_size=32}):
\begin{equation}
    \mathcal{L}_\delta(y, \hat{y}) =
    \begin{cases}
        \frac{1}{2}(y - \hat{y})^2, & \text{if } |y - \hat{y}| \le \delta \\
        \delta \left(|y - \hat{y}| - \frac{1}{2}\delta\right), & \text{otherwise.}
    \end{cases}
\end{equation}

Forecasts reconstructed in VND are evaluated using five standard metrics: RMSE, MAE, MAPE (\%), $R^2$, and Directional Accuracy (DA):
\begin{align}
    \text{RMSE} &= \sqrt{\frac{1}{N}\sum_{i=1}^N (P_i - \hat{P}_i)^2}, \qquad
    \text{MAE} = \frac{1}{N}\sum_{i=1}^N |P_i - \hat{P}_i|, \\
    \text{DA} &= \frac{100\%}{N}\sum_{i=1}^N \mathbb{I}\!\left[\operatorname{sign}(P_{t+h} - P_t) = \operatorname{sign}(\hat{P}_{t+h} - P_t)\right].
\end{align}

\subsection{Single-Step Experiments ($H = 1$) on Holdout Test}
Table~\ref{tab:h1-results} reports single-step next-day closing price results across the 187 Holdout Test sessions (2026-03-05 to 2026-11-20). At the shortest horizon $H = 1$, linear and statistical models remain highly competitive in point accuracy: Linear Regression leads in \textbf{RMSE (1,204.71 VND)} and \textbf{$R^2$ (0.928)}, while ARIMA(5,1,0) achieves the lowest \textbf{MAE (854.10 VND}, MAPE $= 1.18\%$). LSTM tracks price levels closely ($R^2 = 0.926$) and leads clearly in directional accuracy (\textbf{DA = 48.66\%}), whereas 1D-CNN over-smooths predictions, yielding the lowest DA (34.22\%).

\begin{table}[H]
\centering
\caption{Single-step ($H = 1$, $L = 5$) results on the 187-session Holdout Test.}
\label{tab:h1-results}
\small
\begin{tabularx}{\textwidth}{Y C{2.2cm} C{2.0cm} C{1.6cm} C{1.6cm} C{2.2cm}}
\toprule
\textbf{Model} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{MAPE (\%)} & \textbf{$R^2$ Score} & \textbf{DA (\%)} \\
\midrule
Linear Regression & \textbf{1,204.71} & 855.73 & 1.18\% & \textbf{0.928} & 41.71\% \\
ARIMA(5,1,0) & 1,212.08 & \textbf{854.10} & \textbf{1.18\%} & 0.927 & 40.64\% \\
LSTM & 1,220.12 & 880.15 & 1.21\% & 0.926 & \textbf{48.66\%} \\
1D-CNN & 1,270.22 & 945.42 & 1.31\% & 0.920 & 34.22\% \\
\bottomrule
\end{tabularx}
\end{table}

Over the final 80 Holdout sessions (Figure~\ref{fig:h1-traj}), all four trajectories closely track \texttt{CTR.VN}'s decline from 77,000 VND to below 58,000 VND. Scatter and residual plots (Figures~\ref{fig:h1-scatter} and~\ref{fig:h1-residual}) highlight that $R^2 > 0.92$ largely reflects daily price persistence, while residuals $e = y - \hat{y}$ exhibit tail outliers corresponding to $\pm 7\%$ limit sessions.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_single_step_trajectories.png}}
\caption{Single-step $H = 1$ forecast trajectories over the final 80 Holdout Test sessions.}
\label{fig:h1-traj}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_scatter_actual_vs_predicted.png}}
\caption{Actual vs. predicted scatter plots at horizon $H = 1$.}
\label{fig:h1-scatter}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_residual_distribution.png}}
\caption{Residual distribution $e = y - \hat{y}$ across the four models at $H = 1$.}
\label{fig:h1-residual}
\end{figure}

\subsection{Two Walk-Forward CV Protocols and TH1 / TH2 Learning Strategies}
Beyond the 70/15/15 Single-Split, two walk-forward cross-validation protocols are evaluated over the development region ($n_{\text{dev}} = 1,051$ sessions) before scoring on the sealed Holdout Test $[1051..1238]$ (Table~\ref{tab:cv-design}, Figures~\ref{fig:cv-expanding} and~\ref{fig:cv-rolling}):
\begin{itemize}[leftmargin=1.2cm]
    \item \textit{Expanding Window CV (\texttt{main} branch):} Cumulatively grows the training window from index 0 ($0 \rightarrow 600$, $0 \rightarrow 750$, $0 \rightarrow 900$, $0 \rightarrow 1051$) to retain all historical regimes.
    \item \textit{Fixed Rolling Window CV (\texttt{rolling} branch):} Maintains a fixed 600-session training window ($0 \rightarrow 600$, $150 \rightarrow 750$, $300 \rightarrow 900$, $451 \rightarrow 1051$) to test whether discarding older 2022 data improves adaptation to 2025--2026 dynamics.
    \item \textit{TH1 (Cold Start) vs. TH2 (Warm Start):} Under TH1, models reinitialize from scratch per fold (\texttt{seed=42}, \texttt{epochs=20}, \texttt{lr=0.005}). Under TH2 (for LSTM and 1D-CNN), Fold 1 initializes fresh (\texttt{seed=101}, \texttt{epochs=20}, \texttt{lr=0.004}); from Fold 2 through Holdout, weights (\texttt{state\_dict}) are inherited from the preceding fold and fine-tuned with \texttt{warm\_epochs=12}, \texttt{warm\_lr=0.002}.
\end{itemize}

\begin{table}[H]
\centering
\caption{Fold boundaries for Expanding Window CV and Fixed Rolling Window CV.}
\label{tab:cv-design}
\small
\begin{tabularx}{\textwidth}{L{2.8cm}C{2.0cm}C{2.4cm}C{2.4cm}Y}
\toprule
\textbf{CV Protocol} & \textbf{Stage} & \textbf{Train Indices} & \textbf{Eval Indices} & \textbf{Mechanism} \\
\midrule
Expanding (\texttt{main}) & Fold 1 & $0 \rightarrow 600$ & $600 \rightarrow 750$ & Growing training window \\
Expanding (\texttt{main}) & Fold 2 & $0 \rightarrow 750$ & $750 \rightarrow 900$ & Retains full history \\
Expanding (\texttt{main}) & Fold 3 & $0 \rightarrow 900$ & $900 \rightarrow 1051$ & Learning curves benchmark \\
Expanding (\texttt{main}) & Holdout & $0 \rightarrow 1051$ & $1051 \rightarrow 1238$ & Trained on full Dev region \\
\midrule
Rolling (\texttt{rolling}) & Fold 1 & $0 \rightarrow 600$ & $600 \rightarrow 750$ & Fixed 600-session window \\
Rolling (\texttt{rolling}) & Fold 2 & $150 \rightarrow 750$ & $750 \rightarrow 900$ & Drops oldest 150 sessions \\
Rolling (\texttt{rolling}) & Fold 3 & $300 \rightarrow 900$ & $900 \rightarrow 1051$ & Learning curves benchmark \\
Rolling (\texttt{rolling}) & Holdout & $451 \rightarrow 1051$ & $1051 \rightarrow 1238$ & Uses latest 600 sessions only \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{expanding_folds_timeline.png}}
\caption{Fold timeline for Expanding Window CV (\texttt{main} branch).}
\label{fig:cv-expanding}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{rolling_folds_ziczac_timeline.png}}
\caption{Fixed 600-session sliding window timeline for Rolling Window CV (\texttt{rolling} branch).}
\label{fig:cv-rolling}
\end{figure}

\subsection{Single-Step Learning Curves ($H = 1$)}
Monitoring 20-epoch \texttt{HuberLoss} learning curves on Fold 3 (Validation $900..1051$) confirms smooth convergence without overfitting. At $H = 1$ (Figure~\ref{fig:h1-curves}), on the Expanding branch, LSTM reaches \texttt{Best Val = 0.000226} at Epoch 16 and 1D-CNN reaches \texttt{0.000220} at Epoch 17; on the Rolling branch, LSTM plateaus earlier (\texttt{Best Val = 0.000227} at Epoch 13), while 1D-CNN drops steeply from $0.033191$ to $0.000429$ (\texttt{Best Val = 0.000232} at Epoch 18).

\subsection{Walk-Forward CV Comparison: Expanding vs. Rolling and TH1 vs. TH2}
Table~\ref{tab:cv-holdout-h1} summarizes Holdout Test performance after traversing all three CV folds across both branches. The key finding is the consistent benefit of TH2 Warm Start on Fixed Rolling CV:
\begin{itemize}[leftmargin=1.2cm]
    \item For LSTM, TH2 on Rolling CV lowers Holdout MAE from 1,003.28 VND to \textbf{887.94 VND} (\textbf{-11.5\%}) and raises $R^2$ from $0.914$ to \textbf{0.925}. On Expanding CV, TH2 similarly reduces MAE from 1,042.07 to 926.99 VND.
    \item For 1D-CNN, TH2 on Rolling CV lowers Holdout MAE from 987.34 VND to \textbf{903.70 VND} (\textbf{-8.5\%}, $R^2 = 0.924$).
    \item However, TH2 does not uniformly raise DA (remaining around 35.29\%--37.43\%), and its effect on Expanding CV is mixed for 1D-CNN (MAE shifts slightly from 894.05 to 916.31 VND).
\end{itemize}

\begin{table}[H]
\centering
\caption{Holdout Test ($H = 1$) results across Walk-Forward CV branches and TH1 / TH2 strategies.}
\label{tab:cv-holdout-h1}
\small
\begin{tabularx}{\textwidth}{L{2.8cm}L{2.6cm}Y R{1.8cm} R{1.8cm} C{1.3cm} C{1.5cm}}
\toprule
\textbf{CV Branch} & \textbf{Strategy} & \textbf{Model} & \chdr{RMSE\\(VND)} & \chdr{MAE\\(VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
Expanding (\texttt{main}) & TH1 Cold Start & Linear Regression & \textbf{1,204.08} & \textbf{855.31} & \textbf{0.928} & 38.50\% \\
Expanding (\texttt{main}) & TH1 Cold Start & ARIMA(5,1,0) & 1,212.87 & 855.72 & 0.927 & \textbf{41.71\%} \\
Expanding (\texttt{main}) & TH1 Cold Start & LSTM & 1,345.40 & 1,042.07 & 0.910 & 37.43\% \\
Expanding (\texttt{main}) & TH2 Warm Start & LSTM & 1,251.53 & 926.99 & 0.922 & 36.90\% \\
Expanding (\texttt{main}) & TH1 Cold Start & 1D-CNN & 1,241.65 & 894.05 & 0.923 & 40.64\% \\
Expanding (\texttt{main}) & TH2 Warm Start & 1D-CNN & 1,241.68 & 916.31 & 0.923 & 36.90\% \\
\midrule
Rolling (\texttt{rolling}) & TH1 Cold Start & Linear Regression & 1,235.78 & 903.82 & 0.924 & 37.43\% \\
Rolling (\texttt{rolling}) & TH1 Cold Start & ARIMA(5,1,0) & \textbf{1,214.43} & \textbf{858.00} & \textbf{0.927} & \textbf{43.32\%} \\
Rolling (\texttt{rolling}) & TH1 Cold Start & LSTM & 1,314.12 & 1,003.28 & 0.914 & 37.43\% \\
Rolling (\texttt{rolling}) & TH2 Warm Start & LSTM & 1,231.40 & 887.94 & 0.925 & 37.43\% \\
Rolling (\texttt{rolling}) & TH1 Cold Start & 1D-CNN & 1,338.91 & 987.34 & 0.911 & 37.97\% \\
Rolling (\texttt{rolling}) & TH2 Warm Start & 1D-CNN & 1,238.41 & 903.70 & 0.924 & 35.29\% \\
\bottomrule
\end{tabularx}
\end{table}

The $R^2$ heatmap across Fold 1--3 and Holdout (Figure~\ref{fig:h1-heatmap}) and the Rolling CV bar chart (Figure~\ref{fig:rolling-th1-th2}) reveal strong regime dependence: at Fold 2 (clear trend), all models reach $R^2 \approx 0.976$--$0.977$, whereas at Fold 3 (transition regime $900..1051$), $R^2$ dips to $0.861$--$0.874$. Rolling CV trajectories (Figure~\ref{fig:rolling-traj}) confirm faithful tracking of the late-2026 downtrend after discarding 2022 data.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_cv_heatmap_summary.png}}
\caption{$R^2$ heatmap across 3 Folds and Holdout Test for Expanding Window CV (TH1 Cold Start vs. TH2 Warm Start).}
\label{fig:h1-heatmap}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{rolling_cv_th1_vs_th2_comparison.png}}
\caption{$R^2$ and MAE comparison between TH1 Cold Start and TH2 Warm Start on Fixed Rolling CV.}
\label{fig:rolling-th1-th2}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{rolling_cv_holdout_trajectories.png}}
\caption{Final 80 Holdout Test trajectories on the Fixed Rolling CV branch.}
\label{fig:rolling-traj}
\end{figure}

Complete per-fold metrics for both protocols are documented in Tables~\ref{tab:appendix-h1-expanding} and~\ref{tab:appendix-h1-rolling}.

\begingroup
\footnotesize
\begin{longtable}{L{2.6cm}L{1.9cm}L{2.9cm}R{1.8cm}R{1.8cm}C{1.2cm}C{1.3cm}}
\caption{Detailed $H = 1$ Walk-Forward CV metrics on the Expanding (\texttt{main}) branch.}\label{tab:appendix-h1-expanding}\\
\toprule
\textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endfirsthead
\caption[]{Detailed $H = 1$ Walk-Forward CV metrics on the Expanding branch (continued).}\\
\toprule
\textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endhead
\bottomrule
\endfoot
TH1: Cold Start & Fold 1 & Linear Regression & 2,553.91 & 1,750.48 & 0.890 & 47.33\% \\
TH1: Cold Start & Fold 1 & ARIMA(5,1,0) & 2,540.82 & 1,725.83 & 0.891 & 46.67\% \\
TH1: Cold Start & Fold 1 & LSTM & 2,542.15 & 1,729.33 & 0.891 & 45.33\% \\
TH1: Cold Start & Fold 1 & 1D-CNN & 2,569.09 & 1,727.40 & 0.889 & 48.00\% \\
TH2: Warm Start & Fold 1 & LSTM & 2,538.41 & 1,722.12 & 0.891 & 42.67\% \\
TH2: Warm Start & Fold 1 & 1D-CNN & 2,537.78 & 1,708.38 & 0.891 & 50.00\% \\
\midrule
TH1: Cold Start & Fold 2 & Linear Regression & 1,998.93 & 1,371.33 & 0.977 & 32.00\% \\
TH1: Cold Start & Fold 2 & ARIMA(5,1,0) & 2,007.01 & 1,359.47 & 0.977 & 34.00\% \\
TH1: Cold Start & Fold 2 & LSTM & 2,037.04 & 1,422.68 & 0.976 & 31.33\% \\
TH1: Cold Start & Fold 2 & 1D-CNN & 2,003.41 & 1,382.65 & 0.977 & 39.33\% \\
TH2: Warm Start & Fold 2 & LSTM & 1,985.93 & 1,346.72 & 0.977 & 47.33\% \\
TH2: Warm Start & Fold 2 & 1D-CNN & 2,048.36 & 1,408.82 & 0.976 & 45.33\% \\
\midrule
TH1: Cold Start & Fold 3 & Linear Regression & 1,703.96 & 1,149.21 & 0.874 & 43.71\% \\
TH1: Cold Start & Fold 3 & ARIMA(5,1,0) & 1,703.06 & 1,135.63 & 0.874 & 38.41\% \\
TH1: Cold Start & Fold 3 & LSTM & 1,724.32 & 1,170.93 & 0.871 & 43.71\% \\
TH1: Cold Start & Fold 3 & 1D-CNN & 1,788.93 & 1,248.54 & 0.861 & 37.75\% \\
TH2: Warm Start & Fold 3 & LSTM & 1,739.00 & 1,185.29 & 0.868 & 43.71\% \\
TH2: Warm Start & Fold 3 & 1D-CNN & 1,717.29 & 1,172.84 & 0.872 & 44.37\% \\
\midrule
TH1: Cold Start & Holdout Test & Linear Regression & 1,204.08 & 855.31 & 0.928 & 38.50\% \\
TH1: Cold Start & Holdout Test & ARIMA(5,1,0) & 1,212.87 & 855.72 & 0.927 & 41.71\% \\
TH1: Cold Start & Holdout Test & LSTM & 1,345.40 & 1,042.07 & 0.910 & 37.43\% \\
TH1: Cold Start & Holdout Test & 1D-CNN & 1,241.65 & 894.05 & 0.923 & 40.64\% \\
TH2: Warm Start & Holdout Test & LSTM & 1,251.53 & 926.99 & 0.922 & 36.90\% \\
TH2: Warm Start & Holdout Test & 1D-CNN & 1,241.68 & 916.31 & 0.923 & 36.90\% \\
\end{longtable}
\endgroup

\begingroup
\footnotesize
\begin{longtable}{L{2.6cm}L{1.9cm}L{2.9cm}R{1.8cm}R{1.8cm}C{1.2cm}C{1.3cm}}
\caption{Detailed $H = 1$ Walk-Forward CV metrics on the Rolling (\texttt{rolling}) branch.}\label{tab:appendix-h1-rolling}\\
\toprule
\textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endfirsthead
\caption[]{Detailed $H = 1$ Walk-Forward CV metrics on the Rolling branch (continued).}\\
\toprule
\textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
\endhead
\bottomrule
\endfoot
TH1: Cold Start & Fold 1 & Linear Regression & 2,553.91 & 1,750.48 & 0.890 & 47.33\% \\
TH1: Cold Start & Fold 1 & ARIMA(5,1,0) & 2,540.82 & 1,725.83 & 0.891 & 46.67\% \\
TH1: Cold Start & Fold 1 & LSTM & 2,537.04 & 1,715.25 & 0.891 & 46.67\% \\
TH1: Cold Start & Fold 1 & 1D-CNN & 2,569.09 & 1,727.40 & 0.889 & 48.00\% \\
TH2: Warm Start & Fold 1 & LSTM & 2,538.41 & 1,722.12 & 0.891 & 42.67\% \\
TH2: Warm Start & Fold 1 & 1D-CNN & 2,537.78 & 1,708.38 & 0.891 & 50.00\% \\
\midrule
TH1: Cold Start & Fold 2 & Linear Regression & 2,001.92 & 1,373.70 & 0.977 & 30.00\% \\
TH1: Cold Start & Fold 2 & ARIMA(5,1,0) & 2,015.06 & 1,369.75 & 0.977 & 36.00\% \\
TH1: Cold Start & Fold 2 & LSTM & 2,005.34 & 1,425.78 & 0.977 & 47.33\% \\
TH1: Cold Start & Fold 2 & 1D-CNN & 2,040.32 & 1,420.48 & 0.976 & 42.00\% \\
TH2: Warm Start & Fold 2 & LSTM & 2,035.16 & 1,418.78 & 0.976 & 32.00\% \\
TH2: Warm Start & Fold 2 & 1D-CNN & 2,011.90 & 1,399.16 & 0.977 & 39.33\% \\
\midrule
TH1: Cold Start & Fold 3 & Linear Regression & 1,700.60 & 1,148.41 & 0.874 & 40.40\% \\
TH1: Cold Start & Fold 3 & ARIMA(5,1,0) & 1,706.37 & 1,137.83 & 0.873 & 35.76\% \\
TH1: Cold Start & Fold 3 & LSTM & 1,718.21 & 1,153.30 & 0.871 & 43.71\% \\
TH1: Cold Start & Fold 3 & 1D-CNN & 1,752.35 & 1,218.77 & 0.866 & 42.38\% \\
TH2: Warm Start & Fold 3 & LSTM & 1,711.22 & 1,140.11 & 0.873 & 37.75\% \\
TH2: Warm Start & Fold 3 & 1D-CNN & 1,766.27 & 1,188.66 & 0.864 & 42.38\% \\
\midrule
TH1: Cold Start & Holdout Test & Linear Regression & 1,235.78 & 903.82 & 0.924 & 37.43\% \\
TH1: Cold Start & Holdout Test & ARIMA(5,1,0) & 1,214.43 & 858.00 & 0.927 & 43.32\% \\
TH1: Cold Start & Holdout Test & LSTM & 1,314.12 & 1,003.28 & 0.914 & 37.43\% \\
TH1: Cold Start & Holdout Test & 1D-CNN & 1,338.91 & 987.34 & 0.911 & 37.97\% \\
TH2: Warm Start & Holdout Test & LSTM & 1,231.40 & 887.94 & 0.925 & 37.43\% \\
TH2: Warm Start & Holdout Test & 1D-CNN & 1,238.41 & 903.70 & 0.924 & 35.29\% \\
\end{longtable}
\endgroup

% ------------------------------------------
% CHAPTER 4: MULTI-STEP, DEPLOYMENT & SYSTEM BENCHMARK
% ------------------------------------------
\section{Multi-Step Extension ($H = 5, 7$), System Benchmark, and Deployment}

\subsection{Validation Hyperparameter Audit and Multi-Step Convergence ($H = 5, 7$)}
To preserve Holdout Test integrity during tuning, multi-step hyperparameter searches ($H \in \{5, 7\}$) are evaluated strictly on Validation $[866..1051]$ across \texttt{hidden\_dim/channels} $\in \{16, 32, 64\}$, \texttt{lr} $\in \{0.001, 0.002, 0.005\}$, \texttt{weight\_decay} $\in \{0, 10^{-4}\}$, and \texttt{epochs} $\in \{20, 35\}$ using \texttt{AdamW} and \texttt{CosineAnnealingLR}. Table~\ref{tab:tuning} and Figure~\ref{fig:val-audit} confirm that the default LSTM configuration (\texttt{hidden=32, lr=0.005, epochs=20}) achieves the strongest Validation scores at both $H = 5$ ($\text{Val } R^2 = 0.6727$) and $H = 7$ ($\text{Val } R^2 = 0.5583$), closely matching the ARIMA(5,1,0) baseline.

\begin{table}[H]
\centering
\caption{Leak-free Validation (866--1051) hyperparameter audit results.}
\label{tab:tuning}
\small
\begin{tabularx}{\textwidth}{C{1.1cm}L{2.8cm}Y C{1.8cm} C{2.2cm}}
\toprule
\textbf{H} & \textbf{Model} & \textbf{Best Validation Configuration} & \textbf{Val $R^2$} & \textbf{Val MAE (VND)} \\
\midrule
5 & ARIMA(5,1,0) & \texttt{order=(5,1,0)} (Statistical baseline) & 0.6770 & 1,978.9 \\
5 & LSTM & \texttt{hidden=32, lr=0.005, wd=0.0, epochs=20} & 0.6727 & 2,006.6 \\
5 & 1D-CNN & \texttt{channels=32, lr=0.005, wd=1e-4, epochs=35} & 0.6719 & 2,025.7 \\
\midrule
7 & ARIMA(5,1,0) & \texttt{order=(5,1,0)} (Statistical baseline) & 0.5640 & 2,296.1 \\
7 & LSTM & \texttt{hidden=32, lr=0.005, wd=1e-4, epochs=20} & 0.5583 & 2,327.0 \\
7 & 1D-CNN & \texttt{channels=16, lr=0.005, wd=1e-4, epochs=35} & 0.5417 & 2,385.9 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_val_hyperparam_audit.png}}
\caption{Best Validation configurations for LSTM and 1D-CNN compared against ARIMA(5,1,0).}
\label{fig:val-audit}
\end{figure}

Similar stable convergence is observed for multi-step training at $H = 5$ and $H = 7$ (Figures~\ref{fig:h1-curves} and~\ref{fig:ms-curves}). Table~\ref{tab:appendix-learning} summarizes the best Validation epoch at Fold 3 across both CV branches.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h1_learning_curves.png}}
\caption{Fold 3 HuberLoss learning curves at $H = 1$: Expanding (top) and Fixed Rolling (bottom).}
\label{fig:h1-curves}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_learning_curves.png}}
\caption{Multi-step Fold 3 HuberLoss learning curves at $H = 5$ (left) and $H = 7$ (right).}
\label{fig:ms-curves}
\end{figure}

\begin{table}[H]
\centering
\caption{Best Validation HuberLoss epochs at Fold 3 (from 240 logged history rows).}
\label{tab:appendix-learning}
\small
\begin{tabularx}{\textwidth}{L{3.4cm}C{1.2cm}Y C{2.2cm} R{2.4cm} R{2.4cm}}
\toprule
\textbf{CV Protocol} & \textbf{H} & \textbf{Model} & \textbf{Best Epoch} & \textbf{Train Loss} & \textbf{Val Loss} \\
\midrule
Expanding (\texttt{main}) & 1 & 1D-CNN & 17 & 0.000332 & 0.000220 \\
Expanding (\texttt{main}) & 1 & LSTM & 16 & 0.000321 & 0.000226 \\
Expanding (\texttt{main}) & 5 & 1D-CNN & 19 & 0.001102 & 0.000731 \\
Expanding (\texttt{main}) & 5 & LSTM & 18 & 0.001095 & 0.000726 \\
Expanding (\texttt{main}) & 7 & 1D-CNN & 18 & 0.001513 & 0.001013 \\
Expanding (\texttt{main}) & 7 & LSTM & 15 & 0.001489 & 0.000988 \\
\midrule
Rolling (\texttt{rolling}) & 1 & 1D-CNN & 18 & 0.000468 & 0.000232 \\
Rolling (\texttt{rolling}) & 1 & LSTM & 3 & 0.000263 & 0.000227 \\
Rolling (\texttt{rolling}) & 5 & 1D-CNN & 17 & 0.000845 & 0.000749 \\
Rolling (\texttt{rolling}) & 5 & LSTM & 8 & 0.000808 & 0.000726 \\
Rolling (\texttt{rolling}) & 7 & 1D-CNN & 19 & 0.001125 & 0.001005 \\
Rolling (\texttt{rolling}) & 7 & LSTM & 7 & 0.001050 & 0.000988 \\
\bottomrule
\end{tabularx}
\end{table}

\subsection{Multi-Step Forecasting Extension ($H = 5$ and $H = 7$, $L = 5$)}
Extending the horizon to 5 sessions ($H = 5$) and 7 sessions ($H = 7$) clearly differentiates model families (Table~\ref{tab:multistep-results}). At $H = 5$, ARIMA(5,1,0) retains the lowest point errors (\textbf{RMSE = 2,099.07 VND}, \textbf{MAE = 1,531.34 VND}, \textbf{$R^2 = 0.755$}), closely followed by LSTM (MAE $= 1,535.37\text{ VND}$, $R^2 = 0.753$), while LSTM leads in directional accuracy (\textbf{DA = 49.62\%}).

At the longer horizon $H = 7$, LSTM in $I(0)$ log-return space overtakes all competitors across every price-error metric (\textbf{RMSE = 2,393.25 VND}, \textbf{MAE = 1,707.14 VND}, \textbf{MAPE = 2.34\%}, \textbf{$R^2 = 0.665$}), outperforming ARIMA(5,1,0) ($R^2 = 0.660$) and Linear Regression ($R^2 = 0.655$), while 1D-CNN attains the highest directional accuracy (\textbf{DA = 53.67\%}, followed by LSTM at 53.43\%).

\begin{table}[H]
\centering
\caption{Direct Multi-Output ($H = 5$ and $H = 7$, $L = 5$) results on Holdout Test.}
\label{tab:multistep-results}
\small
\begin{tabularx}{\textwidth}{C{1.3cm}Y C{2.0cm} C{2.0cm} C{1.5cm} C{1.4cm} C{1.8cm}}
\toprule
\textbf{H} & \textbf{Model} & \textbf{RMSE (VND)} & \textbf{MAE (VND)} & \textbf{MAPE (\%)} & \textbf{$R^2$} & \textbf{DA (\%)} \\
\midrule
5 & Linear Regression & 2,114.38 & 1,558.24 & 2.15\% & 0.751 & 39.78\% \\
5 & ARIMA(5,1,0) & \textbf{2,099.07} & \textbf{1,531.34} & \textbf{2.11\%} & \textbf{0.755} & 45.14\% \\
5 & LSTM & 2,107.00 & 1,535.37 & 2.11\% & 0.753 & \textbf{49.62\%} \\
5 & 1D-CNN & 2,147.19 & 1,599.21 & 2.20\% & 0.743 & 44.37\% \\
\midrule
7 & Linear Regression & 2,429.85 & 1,768.22 & 2.44\% & 0.655 & 39.86\% \\
7 & ARIMA(5,1,0) & 2,411.39 & 1,736.70 & 2.39\% & 0.660 & 45.15\% \\
7 & LSTM & \textbf{2,393.25} & \textbf{1,707.14} & \textbf{2.34\%} & \textbf{0.665} & 53.43\% \\
7 & 1D-CNN & 2,439.72 & 1,737.54 & 2.38\% & 0.652 & \textbf{53.67\%} \\
\bottomrule
\end{tabularx}
\end{table}

Decomposing error progression step-by-step from $h = 1$ to $h = 7$ (Figure~\ref{fig:step-error} and Table~\ref{tab:appendix-step-mae}), LSTM's error growth flattens in the second half of the horizon: from $h = 5$ (\textbf{1,922.75 VND}) through $h = 6$ (\textbf{2,121.00 VND}) to $h = 7$ (\textbf{2,305.49 VND}), LSTM records the lowest MAE among all models. Note that 2,305.49 VND is the MAE at step $h = 7$ alone, whereas 1,707.14 VND in Table~\ref{tab:multistep-results} is the aggregate MAE across all seven output steps $h = 1 \dots 7$. Figure~\ref{fig:ms-traj} and the multi-step CV heatmaps (Figures~\ref{fig:h5-heatmap} and~\ref{fig:h7-heatmap}) confirm this pattern across cross-validation folds.

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_h5_vs_h7_trajectories.png}}
\caption{Terminal step $t+H$ trajectories over the final 100 Holdout sessions: $H = 5$ (left) and $H = 7$ (right).}
\label{fig:ms-traj}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_error_progression_by_step.png}}
\caption{Step-by-step MAE progression from $h = 1$ to $h = 7$.}
\label{fig:step-error}
\end{figure}

\begin{table}[H]
\centering
\caption{Step-by-step MAE (VND) from $h = 1$ to $h = 7$ on Holdout Test.}
\label{tab:appendix-step-mae}
\small
\begin{tabularx}{\textwidth}{C{1.8cm}R{3.4cm}R{3.2cm}R{3.0cm}Y}
\toprule
\textbf{Step $h$} & \textbf{Linear Regression} & \textbf{ARIMA(5,1,0)} & \textbf{LSTM} & \textbf{1D-CNN} \\
\midrule
$h=1$ & 853.40 & \textbf{852.80} & 865.41 & 1,000.71 \\
$h=2$ & 1,356.14 & 1,351.21 & 1,349.81 & \textbf{1,318.70} \\
$h=3$ & 1,632.66 & 1,609.78 & 1,624.20 & \textbf{1,604.62} \\
$h=4$ & 1,824.23 & 1,790.52 & 1,761.32 & \textbf{1,736.34} \\
$h=5$ & 2,022.98 & 1,979.55 & \textbf{1,922.75} & 1,944.81 \\
$h=6$ & 2,248.59 & 2,192.51 & \textbf{2,121.00} & 2,156.16 \\
$h=7$ & 2,439.52 & 2,380.51 & \textbf{2,305.49} & 2,401.43 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h5_cv_heatmap_summary.png}}
\caption{Multi-step $H = 5$ $R^2$ heatmap across Expanding and Rolling CV folds.}
\label{fig:h5-heatmap}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{h7_cv_heatmap_summary.png}}
\caption{Multi-step $H = 7$ $R^2$ heatmap across Expanding and Rolling CV folds.}
\label{fig:h7-heatmap}
\end{figure}

Tables~\ref{tab:appendix-h5-cv} and~\ref{tab:appendix-h7-cv} report full per-fold and Holdout metrics for $H = 5$ and $H = 7$.

\begingroup
\footnotesize
\begin{longtable}{L{1.8cm}L{1.8cm}L{1.6cm}L{2.7cm}R{1.6cm}R{1.6cm}C{1.0cm}C{1.2cm}}
\caption{Detailed $H = 5$ Walk-Forward CV metrics (Expanding and Rolling).}\label{tab:appendix-h5-cv}\\
\toprule
\textbf{CV Branch} & \textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endfirsthead
\caption[]{Detailed $H = 5$ Walk-Forward CV metrics (continued).}\\
\toprule
\textbf{CV Branch} & \textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endhead
\bottomrule
\endfoot
Expanding & TH1 Cold & Fold 1 & Linear Regression & 4,697.83 & 3,272.60 & 0.626 & 47.12\% \\
Expanding & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 4,620.35 & 3,185.87 & 0.639 & 54.93\% \\
Expanding & TH1 Cold & Fold 1 & LSTM & 4,683.48 & 3,254.56 & 0.629 & 50.41\% \\
Expanding & TH1 Cold & Fold 1 & 1D-CNN & 4,760.47 & 3,310.81 & 0.616 & 48.36\% \\
Expanding & TH1 Cold & Fold 2 & Linear Regression & 3,622.13 & 2,531.05 & 0.923 & 43.56\% \\
Expanding & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 3,613.51 & 2,505.21 & 0.924 & 42.88\% \\
Expanding & TH1 Cold & Fold 2 & LSTM & 4,076.02 & 2,900.47 & 0.903 & 41.10\% \\
Expanding & TH1 Cold & Fold 2 & 1D-CNN & 3,698.54 & 2,627.51 & 0.920 & 43.01\% \\
Expanding & TH1 Cold & Fold 3 & Linear Regression & 3,034.68 & 2,048.42 & 0.608 & 53.74\% \\
Expanding & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3,060.02 & 2,052.72 & 0.601 & 51.97\% \\
Expanding & TH1 Cold & Fold 3 & LSTM & 3,104.15 & 2,079.45 & 0.590 & 50.61\% \\
Expanding & TH1 Cold & Fold 3 & 1D-CNN & 3,066.20 & 2,119.87 & 0.600 & 44.63\% \\
Expanding & TH1 Cold & Holdout & Linear Regression & 2,114.55 & 1,555.86 & 0.751 & 39.56\% \\
Expanding & TH1 Cold & Holdout & ARIMA(5,1,0) & 2,099.64 & 1,531.99 & 0.755 & 45.46\% \\
Expanding & TH1 Cold & Holdout & LSTM & 2,199.66 & 1,634.33 & 0.731 & 43.72\% \\
Expanding & TH1 Cold & Holdout & 1D-CNN & 2,089.03 & 1,517.93 & 0.757 & 51.58\% \\
\midrule
Rolling & TH1 Cold & Fold 1 & Linear Regression & 4,697.83 & 3,272.60 & 0.626 & 47.12\% \\
Rolling & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 4,620.35 & 3,185.87 & 0.639 & 54.93\% \\
Rolling & TH1 Cold & Fold 1 & LSTM & 4,660.66 & 3,224.04 & 0.632 & 50.68\% \\
Rolling & TH1 Cold & Fold 1 & 1D-CNN & 4,760.47 & 3,310.81 & 0.616 & 48.36\% \\
Rolling & TH1 Cold & Fold 2 & Linear Regression & 3,642.52 & 2,546.08 & 0.922 & 40.41\% \\
Rolling & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 3,630.56 & 2,511.82 & 0.923 & 43.15\% \\
Rolling & TH1 Cold & Fold 2 & LSTM & 3,772.04 & 2,668.64 & 0.917 & 41.37\% \\
Rolling & TH1 Cold & Fold 2 & 1D-CNN & 4,056.22 & 2,901.61 & 0.904 & 39.32\% \\
Rolling & TH1 Cold & Fold 3 & Linear Regression & 3,028.10 & 2,088.18 & 0.610 & 45.71\% \\
Rolling & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3,071.84 & 2,071.09 & 0.598 & 43.54\% \\
Rolling & TH1 Cold & Fold 3 & LSTM & 3,080.53 & 2,065.06 & 0.596 & 47.62\% \\
Rolling & TH1 Cold & Fold 3 & 1D-CNN & 3,143.16 & 2,094.06 & 0.580 & 50.88\% \\
Rolling & TH1 Cold & Holdout & Linear Regression & 2,308.79 & 1,762.55 & 0.703 & 37.92\% \\
Rolling & TH1 Cold & Holdout & ARIMA(5,1,0) & 2,098.39 & 1,529.85 & 0.755 & 45.57\% \\
Rolling & TH1 Cold & Holdout & LSTM & 2,165.56 & 1,612.69 & 0.739 & 39.34\% \\
Rolling & TH1 Cold & Holdout & 1D-CNN & 2,162.67 & 1,601.54 & 0.740 & 42.40\% \\
\midrule
Expanding & TH2 Warm & Fold 1 & LSTM & 4,688.62 & 3,237.12 & 0.628 & 48.49\% \\
Expanding & TH2 Warm & Fold 1 & 1D-CNN & 4,661.46 & 3,262.18 & 0.632 & 50.55\% \\
Expanding & TH2 Warm & Fold 2 & LSTM & 3,780.02 & 2,649.95 & 0.916 & 38.90\% \\
Expanding & TH2 Warm & Fold 2 & 1D-CNN & 3,636.88 & 2,572.46 & 0.923 & 44.66\% \\
Expanding & TH2 Warm & Fold 3 & LSTM & 3,080.03 & 2,074.23 & 0.596 & 45.85\% \\
Expanding & TH2 Warm & Fold 3 & 1D-CNN & 3,132.62 & 2,122.30 & 0.582 & 51.16\% \\
Expanding & TH2 Warm & Holdout & LSTM & 2,125.76 & 1,585.27 & 0.748 & 49.29\% \\
Expanding & TH2 Warm & Holdout & 1D-CNN & 2,336.73 & 1,790.40 & 0.696 & 37.92\% \\
Rolling & TH2 Warm & Fold 1 & LSTM & 4,688.62 & 3,237.12 & 0.628 & 48.49\% \\
Rolling & TH2 Warm & Fold 1 & 1D-CNN & 4,661.46 & 3,262.18 & 0.632 & 50.55\% \\
Rolling & TH2 Warm & Fold 2 & LSTM & 3,690.60 & 2,580.47 & 0.920 & 39.04\% \\
Rolling & TH2 Warm & Fold 2 & 1D-CNN & 3,739.78 & 2,676.59 & 0.918 & 39.04\% \\
Rolling & TH2 Warm & Fold 3 & LSTM & 3,086.13 & 2,089.47 & 0.595 & 45.58\% \\
Rolling & TH2 Warm & Fold 3 & 1D-CNN & 3,087.35 & 2,112.70 & 0.594 & 45.58\% \\
Rolling & TH2 Warm & Holdout & LSTM & 2,120.88 & 1,560.59 & 0.750 & 39.56\% \\
Rolling & TH2 Warm & Holdout & 1D-CNN & 2,129.93 & 1,533.12 & 0.748 & 48.42\% \\
\end{longtable}
\endgroup

\begingroup
\footnotesize
\begin{longtable}{L{1.8cm}L{1.8cm}L{1.6cm}L{2.7cm}R{1.6cm}R{1.6cm}C{1.0cm}C{1.2cm}}
\caption{Detailed $H = 7$ Walk-Forward CV metrics (Expanding and Rolling).}\label{tab:appendix-h7-cv}\\
\toprule
\textbf{CV Branch} & \textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endfirsthead
\caption[]{Detailed $H = 7$ Walk-Forward CV metrics (continued).}\\
\toprule
\textbf{CV Branch} & \textbf{Strategy} & \textbf{Stage} & \textbf{Model} & \textbf{RMSE} & \textbf{MAE} & \textbf{$R^2$} & \textbf{DA} \\
\midrule
\endhead
\bottomrule
\endfoot
Expanding & TH1 Cold & Fold 1 & Linear Regression & 5,391.18 & 3,790.20 & 0.492 & 45.63\% \\
Expanding & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 5,215.89 & 3,628.58 & 0.524 & 56.94\% \\
Expanding & TH1 Cold & Fold 1 & LSTM & 5,370.84 & 3,803.98 & 0.496 & 45.93\% \\
Expanding & TH1 Cold & Fold 1 & 1D-CNN & 5,486.81 & 3,871.04 & 0.474 & 48.51\% \\
Expanding & TH1 Cold & Fold 2 & Linear Regression & 4,246.18 & 2,926.40 & 0.894 & 44.84\% \\
Expanding & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 4,244.58 & 2,916.30 & 0.894 & 42.66\% \\
Expanding & TH1 Cold & Fold 2 & LSTM & 4,485.75 & 3,121.47 & 0.882 & 40.28\% \\
Expanding & TH1 Cold & Fold 2 & 1D-CNN & 4,473.49 & 3,119.20 & 0.883 & 42.56\% \\
Expanding & TH1 Cold & Fold 3 & Linear Regression & 3,548.64 & 2,379.38 & 0.468 & 52.12\% \\
Expanding & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3,578.13 & 2,382.19 & 0.459 & 52.32\% \\
Expanding & TH1 Cold & Fold 3 & LSTM & 3,605.19 & 2,422.03 & 0.450 & 46.11\% \\
Expanding & TH1 Cold & Fold 3 & 1D-CNN & 3,632.22 & 2,408.36 & 0.442 & 52.12\% \\
Expanding & TH1 Cold & Holdout & Linear Regression & 2,432.04 & 1,771.01 & 0.654 & 39.94\% \\
Expanding & TH1 Cold & Holdout & ARIMA(5,1,0) & 2,411.81 & 1,737.26 & 0.660 & 45.22\% \\
Expanding & TH1 Cold & Holdout & LSTM & 2,464.28 & 1,815.08 & 0.645 & 38.67\% \\
Expanding & TH1 Cold & Holdout & 1D-CNN & 2,407.85 & 1,750.78 & 0.661 & 46.25\% \\
\midrule
Rolling & TH1 Cold & Fold 1 & Linear Regression & 5,391.18 & 3,790.20 & 0.492 & 45.63\% \\
Rolling & TH1 Cold & Fold 1 & ARIMA(5,1,0) & 5,215.89 & 3,628.58 & 0.524 & 56.94\% \\
Rolling & TH1 Cold & Fold 1 & LSTM & 5,442.13 & 3,882.62 & 0.482 & 45.93\% \\
Rolling & TH1 Cold & Fold 1 & 1D-CNN & 5,486.81 & 3,871.04 & 0.474 & 48.51\% \\
Rolling & TH1 Cold & Fold 2 & Linear Regression & 4,287.79 & 2,950.05 & 0.892 & 43.45\% \\
Rolling & TH1 Cold & Fold 2 & ARIMA(5,1,0) & 4,265.96 & 2,925.96 & 0.893 & 42.16\% \\
Rolling & TH1 Cold & Fold 2 & LSTM & 4,644.83 & 3,283.08 & 0.873 & 40.28\% \\
Rolling & TH1 Cold & Fold 2 & 1D-CNN & 4,616.16 & 3,224.49 & 0.875 & 42.86\% \\
Rolling & TH1 Cold & Fold 3 & Linear Regression & 3,536.40 & 2,439.78 & 0.471 & 45.12\% \\
Rolling & TH1 Cold & Fold 3 & ARIMA(5,1,0) & 3,595.53 & 2,401.97 & 0.453 & 44.53\% \\
Rolling & TH1 Cold & Fold 3 & LSTM & 3,678.71 & 2,587.03 & 0.428 & 42.56\% \\
Rolling & TH1 Cold & Fold 3 & 1D-CNN & 3,620.73 & 2,419.59 & 0.446 & 51.53\% \\
Rolling & TH1 Cold & Holdout & Linear Regression & 2,725.46 & 2,088.05 & 0.565 & 37.88\% \\
Rolling & TH1 Cold & Holdout & ARIMA(5,1,0) & 2,411.16 & 1,735.18 & 0.660 & 46.65\% \\
Rolling & TH1 Cold & Holdout & LSTM & 2,424.63 & 1,745.22 & 0.656 & 47.43\% \\
Rolling & TH1 Cold & Holdout & 1D-CNN & 2,456.71 & 1,786.98 & 0.647 & 47.59\% \\
\midrule
Expanding & TH2 Warm & Fold 1 & LSTM & 5,606.85 & 3,949.25 & 0.450 & 47.62\% \\
Expanding & TH2 Warm & Fold 1 & 1D-CNN & 5,368.04 & 3,778.36 & 0.496 & 50.50\% \\
Expanding & TH2 Warm & Fold 2 & LSTM & 4,425.88 & 3,092.24 & 0.885 & 40.28\% \\
Expanding & TH2 Warm & Fold 2 & 1D-CNN & 4,561.61 & 3,159.99 & 0.878 & 45.14\% \\
Expanding & TH2 Warm & Fold 3 & LSTM & 3,603.29 & 2,434.84 & 0.451 & 43.25\% \\
Expanding & TH2 Warm & Fold 3 & 1D-CNN & 3,858.31 & 2,713.75 & 0.371 & 42.36\% \\
Expanding & TH2 Warm & Holdout & LSTM & 2,488.80 & 1,846.34 & 0.638 & 37.33\% \\
Expanding & TH2 Warm & Holdout & 1D-CNN & 2,605.75 & 1,946.53 & 0.603 & 41.75\% \\
Rolling & TH2 Warm & Fold 1 & LSTM & 5,606.85 & 3,949.25 & 0.450 & 47.62\% \\
Rolling & TH2 Warm & Fold 1 & 1D-CNN & 5,368.04 & 3,778.36 & 0.496 & 50.50\% \\
Rolling & TH2 Warm & Fold 2 & LSTM & 4,309.07 & 2,960.55 & 0.891 & 44.84\% \\
Rolling & TH2 Warm & Fold 2 & 1D-CNN & 4,770.20 & 3,387.18 & 0.866 & 40.67\% \\
Rolling & TH2 Warm & Fold 3 & LSTM & 3,628.99 & 2,500.62 & 0.443 & 42.56\% \\
Rolling & TH2 Warm & Fold 3 & 1D-CNN & 3,662.05 & 2,447.99 & 0.433 & 51.33\% \\
Rolling & TH2 Warm & Holdout & LSTM & 2,422.10 & 1,756.24 & 0.657 & 42.94\% \\
Rolling & TH2 Warm & Holdout & 1D-CNN & 2,443.94 & 1,774.69 & 0.651 & 46.49\% \\
\end{longtable}
\endgroup

\subsection{Direct Multi-Output vs. Recursive Rollout (``4 Old + 1 New'')}
Script \texttt{scripts/run\_recursive\_vs\_direct.py} evaluates two multi-step decoding schemes on Holdout Test: Direct Multi-Output (predicting the full $H$-step vector directly from the true $L = 5$ window) and Recursive Rollout (iteratively predicting $\hat{P}_{t+1}$ with the $H = 1$ checkpoint and sliding the window by appending the predicted value). Table~\ref{tab:direct-rec} and Figure~\ref{fig:direct-rec} highlight a clear trade-off:
\begin{itemize}[leftmargin=1.2cm]
    \item At $H = 5$, LSTM Recursive lowers MAE to \textbf{1,527.14 VND} and lifts DA to \textbf{57.16\%} (vs. 49.62\% for Direct), with a modest $R^2$ dip from $0.753$ to $0.732$.
    \item At $H = 7$, Direct Multi-Output is far superior in both stability and speed ($5.6\times$ faster on LSTM). Conversely, 1D-CNN Recursive suffers severe error compounding: MAE jumps \textbf{+45.8\%} to 2,532.85 VND and $R^2$ falls to $0.408$ (red dashed spike in Figure~\ref{fig:direct-rec}). Because 5 closing prices yield only 4 \texttt{log\_return} steps, passing through \texttt{Conv1d + MaxPool1d(2)} compresses the representation to 2 points, amplifying early-step errors over 7 iterations.
\end{itemize}

\begin{table}[H]
\centering
\caption{Direct Multi-Output vs. Recursive Rollout (``4 old + 1 new'') on Holdout Test.}
\label{tab:direct-rec}
\small
\begin{tabularx}{\textwidth}{C{1.1cm}L{2.7cm}Y R{1.6cm} R{1.6cm} C{1.1cm} C{1.3cm} C{1.5cm}}
\toprule
\textbf{H} & \textbf{Model} & \textbf{Multi-Step Strategy} & \chdr{RMSE\\(VND)} & \chdr{MAE\\(VND)} & \textbf{$R^2$} & \textbf{DA (\%)} & \chdr{P50\\(ms)} \\
\midrule
5 & Linear Regression & Direct Multi-Output & 2,114.38 & 1,558.24 & 0.751 & 39.78\% & \textbf{0.072} \\
5 & Linear Regression & Recursive (4 old + 1 new) & 2,105.64 & 1,550.31 & 0.753 & 40.87\% & 0.388 \\
5 & ARIMA(5,1,0) & Recursive (Kalman/AR) & \textbf{2,099.07} & 1,531.34 & \textbf{0.755} & 45.14\% & 3.412 \\
5 & LSTM & Direct Multi-Output & 2,107.00 & 1,535.37 & 0.753 & 49.62\% & 0.814 \\
5 & LSTM & Recursive (4 old + 1 new) & 2,193.35 & \textbf{1,527.14} & 0.732 & \textbf{57.16\%} & 4.525 \\
5 & 1D-CNN & Direct Multi-Output & 2,147.19 & 1,599.21 & 0.743 & 44.37\% & 0.565 \\
5 & 1D-CNN & Recursive (4 old + 1 new) & 2,571.07 & 2,020.61 & 0.632 & 35.63\% & 2.295 \\
\midrule
7 & Linear Regression & Direct Multi-Output & 2,429.85 & 1,768.22 & 0.655 & 39.86\% & \textbf{0.070} \\
7 & Linear Regression & Recursive (4 old + 1 new) & 2,430.96 & 1,765.94 & 0.654 & 40.73\% & 0.504 \\
7 & ARIMA(5,1,0) & Recursive (Kalman/AR) & 2,411.39 & 1,736.70 & 0.660 & 45.15\% & 17.268 \\
7 & LSTM & Direct Multi-Output & \textbf{2,393.25} & \textbf{1,707.14} & \textbf{0.665} & 53.43\% & 1.060 \\
7 & LSTM & Recursive (4 old + 1 new) & 2,581.26 & 1,789.63 & 0.610 & \textbf{57.93\%} & 5.935 \\
7 & 1D-CNN & Direct Multi-Output & 2,439.72 & 1,737.54 & 0.652 & 53.67\% & 0.952 \\
7 & 1D-CNN & Recursive (4 old + 1 new) & 3,181.99 & 2,532.85 & 0.408 & 35.91\% & 3.262 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{multistep_direct_vs_recursive_comparison.png}}
\caption{Aggregate MAE and step-by-step error propagation ($h = 1 \dots 7$) between Direct (solid) and Recursive (dashed).}
\label{fig:direct-rec}
\end{figure}

\subsection{Compute Latency, Memory Footprint, and Resource Benchmark}
Hardware profiling was executed via \texttt{scripts/run\_benchmark\_resources.py} on a 20-logical-core CPU (\texttt{Intel64 Family 6 Model 186 Stepping 2}), PyTorch \texttt{2.14.0+cpu} (14 threads), and 15.63 GB system RAM (CPU-only). Table~\ref{tab:benchmark-summary} and Figure~\ref{fig:benchmark} summarize compute costs:
\begin{itemize}[leftmargin=1.2cm]
    \item \textit{Single-Query Latency ($B = 1, L = 5$):} Linear Regression is fastest (0.055--0.075 ms), followed by 1D-CNN (0.120--0.197 ms) and LSTM (0.198--0.319 ms). By contrast, ARIMA(5,1,0) takes 2.236--2.651 ms per sample ($8.8\times$--$22\times$ slower) due to per-query Kalman filtering via \texttt{apply(refit=False)}.
    \item \textit{Artifact Size and Batch Throughput:} PyTorch checkpoints occupy only 13.62--14.00 KB (1D-CNN) and 55.15--55.90 KB (LSTM), evaluating the entire Test set in 1.73--3.87 ms. Meanwhile, ARIMA(5,1,0)'s \texttt{.pkl} swells to \textbf{5,644.77 KB} ($\approx 5.51\text{ MB}$) from serializing Kalman covariance matrices and 866 historical observations, taking nearly 1.2 s for a full Test pass.
\end{itemize}

\begin{table}[H]
\centering
\caption{CPU compute and resource benchmark across $H \in \{1, 5, 7\}$.}
\label{tab:benchmark-summary}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabularx}{\textwidth}{c Y r r r r r r}
\toprule
\textbf{H} & \textbf{Model} & \chdr{Params} & \chdr{Artifact\\(KB)} & \chdr{Train\\(s)} & \chdr{P50 $B=1$\\(ms)} & \chdr{Throughput\\(samples/s)} & \chdr{Batch\\(ms)} \\
\midrule
1 & Linear Regression & 6 & 0.63 & 0.0031 & \textbf{0.0548} & 17,639.6 & 0.223 \\
1 & ARIMA(5,1,0) & 6 & 5,644.77 & 0.0915 & 2.6044 & 367.2 & 1,197.225 \\
1 & LSTM & 12,961 & 55.15 & 2.0183 & 0.3189 & 2,900.4 & 3.869 \\
1 & 1D-CNN & 1,793 & 13.62 & 2.2048 & 0.1966 & 3,769.7 & 2.037 \\
\midrule
5 & Linear Regression & 30 & 1.35 & 0.0028 & \textbf{0.0754} & 13,341.1 & 0.217 \\
5 & ARIMA(5,1,0) & 6 & 5,644.77 & 0.0898 & 2.6514 & 365.9 & 1,201.504 \\
5 & LSTM & 13,093 & 55.65 & 1.6945 & 0.1977 & 4,640.7 & 1.927 \\
5 & 1D-CNN & 1,861 & 13.87 & 1.8106 & 0.1200 & 8,006.6 & 2.091 \\
\midrule
7 & Linear Regression & 42 & 1.71 & 0.0026 & \textbf{0.0666} & 13,887.6 & 0.198 \\
7 & ARIMA(5,1,0) & 6 & 5,644.77 & 0.0750 & 2.2362 & 442.4 & 1,194.021 \\
7 & LSTM & 13,159 & 55.90 & 1.6978 & 0.2547 & 3,746.7 & 2.113 \\
7 & 1D-CNN & 1,895 & 14.00 & 1.7257 & 0.1275 & 7,080.9 & 1.731 \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=1.04\textwidth]{ctr_runtime_resource_benchmark.png}}
\caption{Comparison of P50 latency (A), training time (B), checkpoint size (C), and peak Python RAM allocation during inference (D).}
\label{fig:benchmark}
\end{figure}

Hardware and library versions recorded during benchmarking are listed in Table~\ref{tab:appendix-env}.

\begin{table}[H]
\centering
\caption{Hardware environment and software library versions.}
\label{tab:appendix-env}
\small
\begin{tabularx}{\textwidth}{L{5.2cm}Y}
\toprule
\textbf{System Component} & \textbf{Measured Value} \\
\midrule
Operating System & Windows-11-10.0.26300-SP0 \\
Processor (CPU) & Intel64 Family 6 Model 186 Stepping 2, GenuineIntel \\
GPU / CUDA & None (CPU-only, \texttt{cuda\_available: false}) \\
Logical Cores / PyTorch Threads & 20 logical cores / 14 torch threads \\
System RAM / Process RSS & 15.63 GB / 545.46 MB \\
Language \& Core Libraries & Python 3.13.15; PyTorch 2.14.0+cpu; NumPy 2.5.3; Pandas 3.0.5 \\
ML / Statistics / Testing & scikit-learn 1.9.1; statsmodels 0.15.0; SciPy 1.18.1; Optuna 4.9.0; PyTest 9.1.1 \\
\bottomrule
\end{tabularx}
\end{table}

\subsection{Streamlit Web Application (\texttt{app.py}), User Guide, and Automated Testing}
All verified checkpoints are registered in \code{outputs/published/models/registry.json} and served directly by the StockVision Streamlit application (\texttt{app.py}). Users launch the interface from the project root via \texttt{streamlit run app.py}. The interface is organized into a global configuration sidebar on the left and three functional tabs:

\subsubsection*{1. Model \& Display Configuration Sidebar}
In the left sidebar (Figure~\ref{fig:app-tab1-overview}), the ticker \texttt{CTR.VN (HOSE · VND)} and lookback window $L = 5$ are locked, while global controls allow users to:
\begin{itemize}[leftmargin=1.1cm]
    \item \textit{Forecast Horizon \& Multi-Step Strategy:} Select $H \in \{1, 5, 7\}$. For $H > 1$, toggle between Direct Multi-Output and Recursive Rollout (4 old + 1 new repeated $H$ times).
    \item \textit{Evaluation Branch \& Competing Models:} Select checkpoint bundles from Single-Split 70/15/15, Expanding Window CV (TH1/TH2), or Rolling Window CV (TH1/TH2), and toggle any subset of the four models (Linear Regression, ARIMA(5,1,0), LSTM, 1D-CNN).
    \item \textit{Chart Display \& Snapshot Metadata:} Switch between Candlestick (OHLC + Volume) and Close line charts, toggle \texttt{MA20}/\texttt{MA50} overlays, and inspect dataset split counts alongside the four $I(0)$ features.
\end{itemize}

\subsubsection*{2. Tab 1 -- Live Forecast \& Candlestick Explorer (Live CTR.VN)}
This module supports real-time market monitoring and $H$-step inference in three steps:
\begin{enumerate}[leftmargin=1.1cm]
    \item \textit{Data Sync \& Market KPIs (Figure~\ref{fig:app-tab1-overview}):} Click \textit{Refresh immediately from Yahoo Finance API} to fetch the latest data (15-minute cache, automatic filtering of \texttt{Volume=0} holidays, and \texttt{1h} candle fallback if daily feeds lag). Four KPI cards (Latest Close, Day Range, 52-Week High/Low, Volume) and the latest 5 actual closing prices ($t-4 \dots t$) are displayed.
    \item \textit{Candlestick Chart \& HOSE Price Limits (Figure~\ref{fig:app-tab1-forecast-chart}):} Select a viewing window (3 months, 6 months, 1 year, or 5-year overview with Rangeslider) to inspect $H$-step model trajectories against the HOSE $\pm 7\%$ daily ceiling/floor bands.
    \item \textit{What-If Simulation, Forecast Tables \& Raw OHLCV (Figures~\ref{fig:app-tab1-whatif}--\ref{fig:app-tab1-tables}):} Enable the \textit{What-If} checkbox to manually adjust the 5 input closing prices and observe instant re-inference. Below the chart are the detailed $H$-step forecast table (with \% change from $t$), live single-pass latency (\texttt{ms}) and checkpoint resource table, and an expandable raw OHLCV data table.
\end{enumerate}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_overview.png}}
\caption{StockVision (\texttt{app.py}) overview: left configuration sidebar, market KPI strip, and the 5-session input window on Tab 1.}
\label{fig:app-tab1-overview}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_forecast_chart.png}}
\caption{Tab 1 -- Interactive Plotly Candlestick chart (\texttt{Candlestick + Volume + MA20}) with 4-model forecasts and HOSE $\pm 7\%$ limits.}
\label{fig:app-tab1-forecast-chart}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_whatif.png}}
\caption{Tab 1 -- Academic \textit{What-If} simulation mode allowing manual editing of the 5 input closing prices.}
\label{fig:app-tab1-whatif}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab1_tables.png}}
\caption{Tab 1 -- Detailed $H$-step forecast table, live inference latency (\texttt{ms}), checkpoint resources, and raw OHLCV expander.}
\label{fig:app-tab1-tables}
\end{figure}

\subsubsection*{3. Tab 2 -- Historical Backtest (Holdout Test)}
This module audits checkpoint accuracy across the 187 sealed Holdout Test sessions (Figures~\ref{fig:app-tab2-chart}--\ref{fig:app-tab2-tables}):
\begin{itemize}[leftmargin=1.1cm]
    \item Drag the Origin index slider ($t$) to select any historical test origin; the chart overlays historical candles, actual out-of-sample candles, and predicted trajectories from the selected models.
    \item Inspect side-by-side tables for the $L=5$ window and 4 stationary $I(0)$ features, step-by-step Forecast vs. Actual errors (VND) at the chosen origin, overall Holdout Test metrics, and live inference latency.
\end{itemize}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab2_backtest_chart.png}}
\caption{Tab 2 -- Holdout Test backtesting with interactive Origin slider and actual out-of-sample trajectory comparison.}
\label{fig:app-tab2-chart}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab2_backtest_tables.png}}
\caption{Tab 2 -- $L=5$ input window with 4 $I(0)$ features, per-step Origin error table, and Holdout Test summary metrics.}
\label{fig:app-tab2-tables}
\end{figure}

\subsubsection*{4. Tab 3 -- Performance Tables, Resources \& EDA}
This module provides direct access to all published experimental artifacts without opening notebooks (Figures~\ref{fig:app-tab3-tables}--\ref{fig:app-tab3-eda}):
\begin{itemize}[leftmargin=1.1cm]
    \item Select any of the 7 published result tables via radio buttons (H=1 Single-Split, Expanding Window CV, Fixed Rolling Window CV, Multi-step H=5/H=7, Direct vs. Recursive, Step-by-step MAE progression, and CPU/RAM Resource Benchmark).
    \item Browse any of the 16 native-resolution plots covering EDA, reduced $I(0)$ features, and model evaluation.
\end{itemize}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab3_tables.png}}
\caption{Tab 3 -- Interactive viewer for the 7 published benchmark tables on \texttt{CTR.VN} ($L=5$).}
\label{fig:app-tab3-tables}
\end{figure}

\begin{figure}[H]
\centering
\makebox[\textwidth][c]{\includegraphics[width=0.96\textwidth]{app_tab3_eda_plots.png}}
\caption{Tab 3 -- Built-in catalog of 16 native-resolution EDA, $I(0)$ feature, and model evaluation plots.}
\label{fig:app-tab3-eda}
\end{figure}

In parallel, the entire core codebase from layer \texttt{L0} to \texttt{L4} is covered by an automated PyTest suite (\texttt{tests/}, \textbf{97 unit and integration tests}) verifying tensor shape contracts (\texttt{ShapeError}), anti-leakage boundaries (\texttt{LeakageError}), VND price reconstruction accuracy, and all five evaluation metrics.

% ------------------------------------------
% CHAPTER 5: DISCUSSION, LIMITATIONS & CONCLUSION
% ------------------------------------------
\section{Discussion, Limitations, and Conclusion}

\subsection{Answers to the Three Research Questions}
\begin{itemize}[leftmargin=1.2cm]
    \item \textit{Research Question 1 (Deep Learning vs. Baselines by Horizon):} On noisy financial series with a short $L = 5$ window, Linear Regression and ARIMA(5,1,0) retain an advantage in point errors at $H = 1$ and $H = 5$. When extending to $H = 7$, however, LSTM leads across RMSE (\textbf{2,393.25 VND}), MAE (\textbf{1,707.14 VND}), MAPE (\textbf{2.34\%}), and $R^2$ (\textbf{0.665}), demonstrating superior capture of multi-step non-linear structure.
    \item \textit{Research Question 2 (Input Representation and Stationarity):} Transforming prices to $I(0)$ space (\texttt{1F log\_return}) is essential to prevent OOD collapse in deep networks. Moreover, $R^2 > 0.92$ at $H = 1$ largely reflects price-level continuity, whereas Directional Accuracy reveals the true difficulty of predicting daily direction (34.22\%--48.66\% at $H = 1$ and 39.86\%--53.67\% at $H = 7$).
    \item \textit{Research Question 3 (CV, Multi-Step Strategy, and Compute Cost):} Combining Fixed Rolling CV with Warm Start (TH2) reduces deep-model MAE by \textbf{8.5\%--11.5\%} during regime shifts. With $L = 5$, Direct Multi-Output on LSTM is the safest choice for $H = 7$, delivering the highest accuracy alongside \textbf{0.255 ms} CPU latency and a \textbf{55.90 KB} footprint.
\end{itemize}

\subsection{Limitations and Future Work}
Four limitations are transparently noted: (i) the dataset covers a single ticker (\texttt{CTR.VN}, 1,238 sessions), making results sensitive to its liquidity profile and 2022--2026 market cycles; (ii) fixing $L = 5$ ensures fair comparison but leaves only 4 \texttt{log\_return} steps, disadvantaging 1D-CNN's \texttt{MaxPool1d(2)} under Recursive rollout; (iii) the \texttt{1F / 4F / Close} ablation ran post-hoc on Holdout Test and therefore does not constitute independent feature selection; and (iv) DA values near 50\% indicate that forecasts should not be used as standalone automated trading signals without risk management.

Future extensions include multi-ticker validation across the VN30/HOSE universe, expanding lookback windows $L \in \{10, 20, 30\}$ with strict Validation-only feature selection before testing on a fresh Holdout set, and incorporating lagged macroeconomic or foreign-flow indicators.

\subsection{Conclusion}
StockVision establishes a complete, leak-free experimental pipeline for \texttt{CTR.VN} stock price forecasting. Empirical evidence confirms that ARIMA(5,1,0) and Linear Regression remain strong at $H = 1$ and $H = 5$, while Direct LSTM in $I(0)$ \texttt{log\_return} space is the optimal candidate at $H = 7$ in price accuracy ($R^2 = 0.665$), real-time CPU latency (0.255 ms), and compact storage (55.90 KB).

% ------------------------------------------
% REFERENCES (IEEE)
% ------------------------------------------
\newpage
\section*{REFERENCES}
\addcontentsline{toc}{section}{References}
\begin{enumerate}[label={[\arabic*]}, leftmargin=1.2cm]
    \item S. Hochreiter and J. Schmidhuber, ``Long Short-Term Memory,'' \textit{Neural Computation}, vol. 9, no. 8, pp. 1735--1780, Nov. 1997.
    \item G. E. P. Box, G. M. Jenkins, G. C. Reinsel, and G. M. Ljung, \textit{Time Series Analysis: Forecasting and Control}, 5th ed. Hoboken, NJ: John Wiley \& Sons, 2015.
    \item S. Bai, J. Z. Kolter, and V. Koltun, ``An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling,'' \textit{arXiv preprint arXiv:1803.01271}, 2018.
    \item A. Paszke et al., ``PyTorch: An Imperative Style, High-Performance Deep Learning Library,'' in \textit{Advances in Neural Information Processing Systems (NeurIPS)}, vol. 32, pp. 8024--8035, 2019.
    \item S. Seabold and J. Perktold, ``Statsmodels: Econometric and Statistical Modeling with Python,'' in \textit{Proc. 9th Python in Science Conference (SciPy)}, pp. 92--96, 2010.
    \item Ho Chi Minh City Stock Exchange (HOSE), \textit{Trading Regulations at Ho Chi Minh City Stock Exchange ($\pm 7\%$ Daily Price Limit and Settlement Cycle)}, 2024.
\end{enumerate}

% ------------------------------------------
% APPENDIX: REPRODUCIBILITY & ARTIFACT CATALOG
% ------------------------------------------
\newpage
\appendix
\section*{Appendix: Experimental Reproducibility and Artifact Catalog}
\addcontentsline{toc}{section}{Appendix: Experimental Reproducibility and Artifact Catalog}

To reproduce all \texttt{CTR.VN} experiments for both single-step ($H = 1$) and multi-step ($H \in \{5, 7\}$) horizons in StockVision, use the locked configuration in \texttt{config/default\_config.yaml} below and execute the verification, benchmarking, and PDF compilation commands.

\begin{lstlisting}[language=Python, caption={Standard reproducibility configuration for CTR.VN (config/default\_config.yaml).}]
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

Commands for testing, serving, and report compilation:
\begin{itemize}[leftmargin=1.2cm]
    \item Automated test suite (\texttt{L0--L4}): \texttt{pytest -q} (\textbf{97/97 passed}, with 4 \texttt{FutureWarning} notices from \texttt{statsmodels.adfuller}).
    \item Reproduce single-step, multi-step, ablation, and resource benchmarks: run scripts under \texttt{scripts/} (\texttt{run\_pure\_h1\_experiments.py}, \texttt{run\_pure\_multistep\_experiments.py}, \texttt{run\_recursive\_vs\_direct.py}, \texttt{run\_input\_ablation.py}, \texttt{run\_benchmark\_resources.py}).
    \item Launch the interactive Streamlit web application: \texttt{streamlit run app.py}.
    \item Generate LaTeX source and compile PDF via XeLaTeX: \texttt{python report/final\_submission/compile\_report.py --clean}.
\end{itemize}

\begin{table}[H]
\centering
\caption{Catalog of published CSV and JSON source artifacts in \texttt{outputs/published/}.}
\label{tab:appendix-catalog}
\small
\begin{tabularx}{\textwidth}{L{6.8cm}Y}
\toprule
\textbf{Source File} & \textbf{Role in Report} \\
\midrule
\code{eda/eda_summary.json} & Train descriptive statistics and ADF stationarity tests. \\
\code{benchmark_environment.json} & CPU/RAM hardware specs and library versions. \\
\code{h1_single_step_results.csv} & Single-step Holdout Test results ($H = 1$). \\
\code{h1_cv_expanding_results.csv} & Full Expanding CV fold and Holdout results ($H = 1$). \\
\code{rolling_cv_th1_th2_results.csv} & Full Rolling CV fold and Holdout results ($H = 1$). \\
\code{multistep_h5_h7_results.csv} & Multi-step Holdout Test results ($H = 5, 7$). \\
\code{multistep_h5_cv_th1_th2_results.csv} & Full multi-step CV fold results at $H = 5$. \\
\code{multistep_h7_cv_th1_th2_results.csv} & Full multi-step CV fold results at $H = 7$. \\
\code{multistep_direct_vs_recursive.csv} & Direct Multi-Output vs. Recursive Rollout comparison. \\
\code{multistep_step_by_step_metrics.csv} & Step-by-step MAE progression ($h = 1 \dots 7$). \\
\code{input_ablation_results.csv} & Post-hoc 3-configuration input ablation (1F / 4F / Close). \\
\code{learning_curves_history.csv} & 20-epoch Train/Val HuberLoss history at Fold 3. \\
\code{model_benchmark_resources.csv} & Parameter counts, P50/P95 latency, RAM, and disk footprint. \\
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
