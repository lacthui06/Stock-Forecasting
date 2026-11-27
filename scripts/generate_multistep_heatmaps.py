# -*- coding: utf-8 -*-
"""
Sinh Performance Heatmap R2 theo Fold (Fold 1, Fold 2, Fold 3, Holdout Test)
và Chien Luoc (TH1 Cold Start vs TH2 Warm Start) cho da buoc H=5 va H=7
tren co phieu CTR.VN (L=5), bao gom ca Expanding CV (main) va Rolling CV (rolling).

Xuat ra:
- outputs/published/multistep_h5_cv_th1_th2_results.csv
- outputs/published/multistep_h7_cv_th1_th2_results.csv
- outputs/published/plots/h5_cv_heatmap_summary.png
- outputs/published/plots/h7_cv_heatmap_summary.png
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_pure_h1_experiments import L, MODELS_LIST, TICKER, eval_stage_models


def run_cv_for_horizon(c_vals: np.ndarray, n_dev: int, n_total: int, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp_stages = [
        ("Fold 1", 0, 600, 600, 750),
        ("Fold 2", 0, 750, 750, 900),
        ("Fold 3", 0, 900, 900, n_dev),
        ("Holdout Test", 0, n_dev, n_dev, n_total),
    ]
    roll_stages = [
        ("Fold 1", 0, 600, 600, 750),
        ("Fold 2", 150, 750, 750, 900),
        ("Fold 3", 300, 900, 900, n_dev),
        ("Holdout Test", n_dev - 600, n_dev, n_dev, n_total),
    ]

    def _run(stages, branch_name: str) -> pd.DataFrame:
        rows = []
        prev_states = None
        for sname, s_tr, e_tr, s_ev, e_ev in stages:
            stage_rows, _, _, prev_states, _ = eval_stage_models(
                c_vals, s_tr, e_tr, s_ev, e_ev, lookback=L, horizon=horizon, prev_states=prev_states
            )
            for strat, mname, met in stage_rows:
                rows.append(
                    {
                        "Mã CP": TICKER,
                        "Nhánh CV": branch_name,
                        "Horizon": f"H={horizon}",
                        "Chiến Lược": strat,
                        "Fold": sname,
                        "Mô Hình": mname,
                        "RMSE": round(met.rmse, 3),
                        "MAE": round(met.mae, 3),
                        "R2": round(met.r2, 3),
                        "DA (%)": round(met.directional_accuracy, 2),
                    }
                )
        return pd.DataFrame(rows)

    return _run(exp_stages, "Expanding CV (main)"), _run(roll_stages, "Rolling CV (rolling)")


def plot_horizon_heatmap(df_exp: pd.DataFrame, df_roll: pd.DataFrame, horizon: int, out_path: Path) -> None:
    col_specs = [
        ("TH1: Cold Start", "Fold 1", "Fold 1\n(Cold)"),
        ("TH1: Cold Start", "Fold 2", "Fold 2\n(Cold)"),
        ("TH1: Cold Start", "Fold 3", "Fold 3\n(Cold)"),
        ("TH1: Cold Start", "Holdout Test", "Holdout Test\n(Cold)"),
        ("TH2: Warm Start", "Fold 1", "Fold 1\n(Warm)"),
        ("TH2: Warm Start", "Fold 2", "Fold 2\n(Warm)"),
        ("TH2: Warm Start", "Fold 3", "Fold 3\n(Warm)"),
        ("TH2: Warm Start", "Holdout Test", "Holdout Test\n(Warm)"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 9.6), dpi=200)
    plt.subplots_adjust(hspace=0.38, top=0.88, bottom=0.08, left=0.14, right=0.88)
    fig.suptitle(
        f"CTR.VN (L={L}, H={horizon}) — Performance Heatmap R² theo Fold & TH1/TH2",
        fontsize=14.5,
        fontweight="bold",
        y=0.96,
    )

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#f1f5f9")
    all_r2 = pd.concat([df_exp["R2"], df_roll["R2"]])
    vmin_val = max(-0.2, min(0.50, float(all_r2.min()) - 0.05))
    norm = mcolors.Normalize(vmin=vmin_val, vmax=1.0)

    im = None
    for ax, df_cv, subtitle in [
        (axes[0], df_exp, "Nhánh Expanding Window CV (main)"),
        (axes[1], df_roll, "Nhánh Fixed Rolling Window CV (rolling, 600 phiên)"),
    ]:
        mat = np.full((len(MODELS_LIST), len(col_specs)), np.nan)
        for r_i, mname in enumerate(MODELS_LIST):
            for c_i, (strat, fold, _) in enumerate(col_specs):
                sub = df_cv[
                    (df_cv["Mô Hình"] == mname) & (df_cv["Chiến Lược"] == strat) & (df_cv["Fold"] == fold)
                ]["R2"].values
                if len(sub) > 0:
                    mat[r_i, c_i] = sub[0]

        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")
        ax.axvline(3.5, color="#dc2626", lw=2.2, linestyle="--")

        for r_i in range(len(MODELS_LIST)):
            for c_i in range(len(col_specs)):
                v = mat[r_i, c_i]
                if np.isnan(v):
                    ax.text(c_i, r_i, "N/A\n(OLS/Stat)", ha="center", va="center", fontsize=8.8, color="#64748b")
                else:
                    txt_color = "white" if v >= (vmin_val + 1.0) * 0.52 else "#0f172a"
                    ax.text(c_i, r_i, f"{v:.3f}", ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_color)

        ax.set_yticks(range(len(MODELS_LIST)))
        ax.set_yticklabels(MODELS_LIST, fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(len(col_specs)))
        ax.set_xticklabels([c[2] for c in col_specs], fontsize=9.2, fontweight="bold")
        ax.set_title(subtitle, fontsize=12, fontweight="bold", pad=10)

    cax = fig.add_axes([0.90, 0.12, 0.018, 0.72])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("R² Score", fontsize=11, fontweight="bold")

    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(ROOT_DIR / "data" / "raw" / f"{TICKER}.csv", index_col=0, parse_dates=True).dropna()
    c_vals = df["Close"].values
    n = len(c_vals)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    n_dev = n_tr + n_va

    pub_dir = ROOT_DIR / "outputs" / "published"
    plots_dir = pub_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for horizon in (5, 7):
        print(f"Running Expanding & Rolling CV Heatmaps for {TICKER} (L={L}, H={horizon})...")
        df_exp, df_roll = run_cv_for_horizon(c_vals, n_dev, n, horizon)
        df_all = pd.concat([df_exp, df_roll], ignore_index=True)
        csv_path = pub_dir / f"multistep_h{horizon}_cv_th1_th2_results.csv"
        df_all.to_csv(csv_path, index=False, encoding="utf-8")

        png_path = plots_dir / f"h{horizon}_cv_heatmap_summary.png"
        plot_horizon_heatmap(df_exp, df_roll, horizon, png_path)
        print(f"  [OK] Saved {csv_path.name} & {png_path.name}")


if __name__ == "__main__":
    main()
