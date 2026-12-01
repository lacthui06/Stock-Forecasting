# Final Submission Report

`report.pdf` is the complete English technical report for the **StockVision** (`CTR.VN`) stock price forecasting project. The content follows the end-to-end experimental pipeline in `walkthrough.md`: chronological data partitioning -> EDA & stationarity testing -> feature engineering -> model architecture design -> validation configuration selection -> holdout & walk-forward cross-validation -> multi-step forecasting ($H \in \{1, 5, 7\}$) -> CPU resource benchmarking and Streamlit deployment.

The report is self-contained inside `generate_report.py` and embeds 35 published PNG figures directly from `outputs/published/plots/`, `outputs/published/eda/`, and `report/final_submission/figures/` without duplicating plot files. All metrics are sourced from verified artifacts under `outputs/published/`.

## Files in This Directory

- `report.pdf`: Compiled PDF report.
- `report.tex`: Generated LaTeX source extracted and underscore-cleaned from `generate_report.py`.
- `generate_report.py`: Self-contained report generator holding the full LaTeX source (`LATEX_CODE`), including all sections, tables, figures, and appendices.
- `compile_report.py`: Extracts `LATEX_CODE` from `generate_report.py`, escapes unescaped underscores in prose while preserving paths/labels/math/code, and compiles `report.tex` via XeLaTeX.
- `figures/`: Cover logo (`uth_logo.png`) and Streamlit UI screenshots (`app_tab*.png`).

## Recompiling the Report

From the project root, run:

```powershell
python report/final_submission/generate_report.py
python report/final_submission/compile_report.py --clean
```

Requires XeLaTeX (TeX Live / MiKTeX) with Times New Roman and Courier New system fonts.
