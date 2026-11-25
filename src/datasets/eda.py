"""Exploratory Data Analysis (EDA) & Stationarity Testing for StockVision.

Strictly follows DD-04 and E03:
- Statistical testing (ADF, KPSS, ACF, PACF) runs EXCLUSIVELY on the Train split.
- Test and validation statistics are NEVER computed during the modeling setup.
- Produces full-width, publication-quality visualizations and reproducible JSON reports.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from src.datasets.schema import ADFResult, AutocorrResult, EDAReport, KPSSResult, SplitManifest
from src.utils.errors import DataQualityError, LeakageError
from src.utils.io import relpath_str, write_json
from src.utils.logging_utils import get_logger
from src.utils.plotting import apply_style, save_figure

logger = get_logger(__name__)


def adf_report(series: Union[np.ndarray, pd.Series]) -> ADFResult:
    """Run Augmented Dickey-Fuller stationarity test.

    Null Hypothesis (H0): Series has a unit root (non-stationary).
    Alternative (H1): Series is stationary.
    Significance level: alpha = 0.05.
    """
    clean_series = pd.Series(series).dropna()
    if len(clean_series) < 10:
        raise DataQualityError("Insufficient observations for ADF test.")

    res = adfuller(clean_series, autolag="AIC")
    stat = float(res[0])
    p_val = float(res[1])
    used_lag = int(res[2])
    n_obs = int(res[3])
    crit = {k: float(v) for k, v in res[4].items()}
    is_stationary = bool(p_val < 0.05)

    return ADFResult(
        test_statistic=stat,
        p_value=p_val,
        used_lag=used_lag,
        n_obs=n_obs,
        critical_values=crit,
        is_stationary=is_stationary
    )


def kpss_report(series: Union[np.ndarray, pd.Series]) -> KPSSResult:
    """Run KPSS stationarity test.

    Null Hypothesis (H0): Series is trend-stationary / stationary around a deterministic trend.
    Alternative (H1): Series has a unit root (non-stationary).
    Significance level: alpha = 0.05.
    """
    clean_series = pd.Series(series).dropna()
    if len(clean_series) < 10:
        raise DataQualityError("Insufficient observations for KPSS test.")

    # nlags='auto' is standard in statsmodels; suppress interpolation warning outside lookup table
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        res = kpss(clean_series, regression="c", nlags="auto")

    stat = float(res[0])
    p_val = float(res[1])
    lags = int(res[2])
    crit = {k: float(v) for k, v in res[3].items()}
    is_stationary = bool(p_val >= 0.05)

    return KPSSResult(
        test_statistic=stat,
        p_value=p_val,
        lags=lags,
        critical_values=crit,
        is_stationary=is_stationary
    )


def acf_pacf_report(series: Union[np.ndarray, pd.Series], nlags: int = 40) -> AutocorrResult:
    """Compute Autocorrelation Function (ACF) and Partial Autocorrelation Function (PACF)."""
    clean_series = pd.Series(series).dropna()
    effective_lags = min(nlags, len(clean_series) // 2 - 1)

    acf_vals = acf(clean_series, nlags=effective_lags, fft=True)
    pacf_vals = pacf(clean_series, nlags=effective_lags, method="ywm")

    return AutocorrResult(
        lags=list(range(len(acf_vals))),
        acf_values=[float(v) for v in acf_vals],
        pacf_values=[float(v) for v in pacf_vals]
    )


def _plot_train_diagnostics(series: pd.Series, output_dir: Path) -> List[str]:
    """Save train-only decomposition, volatility and calendar diagnostics (docs/time_series.md)."""
    dates = f"{series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d}"
    
    # 1. Decomposition: Level, Trend, Seasonality, Noise (docs/time_series.md)
    decomposition = seasonal_decompose(series, model="additive", period=5, extrapolate_trend="period")
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    for axis, label, values in zip(
        axes,
        ("Observed (Level)", "Trend", "Seasonality", "Noise (Residual)"),
        (series, decomposition.trend, decomposition.seasonal, decomposition.resid),
    ):
        axis.plot(values.index, values, linewidth=0.8)
        axis.set_ylabel(label)
    fig.suptitle(f"Phân Rã Chuỗi Thời Gian (Decomposition: Level, Trend, Seasonality, Noise) · {dates}", fontsize=12, fontweight="bold")
    decomposition_path = save_figure(fig, output_dir / "eda_decomposition.png")

    returns = np.log(series.where(series > 0)).diff() * 100
    fig, (returns_ax, volatility_ax) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    returns_ax.plot(returns.index, returns, linewidth=0.7)
    returns_ax.axhline(0, color="gray", linewidth=0.7)
    returns_ax.set_ylabel("Daily log return (%)")
    for sessions in (20, 60):
        volatility = returns.rolling(sessions).std() * np.sqrt(252)
        volatility_ax.plot(volatility.index, volatility, label=f"{sessions} sessions")
    volatility_ax.set_ylabel("Annualized volatility (%)")
    volatility_ax.legend()
    fig.suptitle(f"Train returns and rolling volatility · {dates}")
    volatility_path = save_figure(fig, output_dir / "eda_rolling_volatility.png")

    # 2. Day-of-Week & Monthly Boxplot (docs/time_series.md)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    weekday_names = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6"]
    month_names = [f"T{i}" for i in range(1, 13)]

    dow_groups = [returns[returns.index.dayofweek == i].dropna().values for i in range(5)]
    axes[0].boxplot(dow_groups, patch_artist=True,
                    boxprops=dict(facecolor="#dbeafe", color="#1d4ed8"),
                    medianprops=dict(color="#b91c1c", linewidth=1.5))
    axes[0].set_xticks(range(1, 6), weekday_names)
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_title("Chu kỳ Tuần: Biểu đồ hộp theo ngày trong tuần (Day-of-Week Boxplot)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Daily log return (%)")
    axes[0].grid(True, alpha=0.3)

    m_groups = [returns[returns.index.month == i].dropna().values for i in range(1, 13)]
    axes[1].boxplot(m_groups, patch_artist=True,
                    boxprops=dict(facecolor="#dcfce7", color="#15803d"),
                    medianprops=dict(color="#b91c1c", linewidth=1.5))
    axes[1].set_xticks(range(1, 13), month_names)
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_title("Chu kỳ Tháng: Biểu đồ hộp theo tháng trong năm (Monthly Boxplot)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Daily log return (%)")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"Phân Tích Chu Kỳ Tuần & Tháng Qua Biểu Đồ Hộp (Day-of-Week & Monthly Boxplot) · {dates}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    calendar_path = save_figure(fig, output_dir / "eda_calendar_effects.png")
    return [str(path) for path in (decomposition_path, volatility_path, calendar_path)]


def run_eda(
    df: pd.DataFrame,
    manifest: SplitManifest,
    output_dir: Optional[Union[str, Path]] = None,
    target_col: str = "Close",
    ticker: str = "CTR.VN",
    currency: Optional[str] = None,
) -> EDAReport:
    """Execute complete exploratory data analysis strictly on the Train partition.

    Args:
        df: Clean price DataFrame with DatetimeIndex.
        manifest: Locked SplitManifest.
        output_dir: Optional directory path to save high-resolution figures and json summary.
        target_col: Target column name (default: "Close").
        ticker: Stock symbol label for figure titles (default: "CTR.VN").
        currency: Currency unit label (auto-inferred as VND for *.VN, otherwise USD).

    Returns:
        EDAReport containing stationarity tests, descriptive stats, and figure paths.
    """
    unit = currency or ("VND" if ticker.upper().endswith(".VN") else "USD")
    if target_col not in df.columns:
        raise DataQualityError(f"Target column '{target_col}' not found in DataFrame.")

    # Strict isolation: Train slice ONLY
    t_start, t_end = manifest.train_indices
    train_df = df.iloc[t_start:t_end]
    train_series = train_df[target_col].astype(np.float64)

    logger.info(
        "Running EDA strictly on Train partition: %d rows from %s to %s",
        len(train_series), manifest.train_dates[0], manifest.train_dates[1]
    )

    # First difference
    diff1_series = train_series.diff().dropna()

    # Stationarity tests
    orig_adf = adf_report(train_series)
    diff_adf = adf_report(diff1_series)

    # Descriptive statistics
    desc = {
        "count": int(train_series.count()),
        "mean": float(train_series.mean()),
        "std": float(train_series.std()),
        "min": float(train_series.min()),
        "q25": float(train_series.quantile(0.25)),
        "median": float(train_series.median()),
        "q75": float(train_series.quantile(0.75)),
        "max": float(train_series.max()),
        "skewness": float(stats.skew(train_series)),
        "kurtosis": float(stats.kurtosis(train_series)),
        "diff1_mean": float(diff1_series.mean()),
        "diff1_std": float(diff1_series.std()),
        "diff1_skewness": float(stats.skew(diff1_series)),
        "diff1_kurtosis": float(stats.kurtosis(diff1_series)),
    }

    fig_paths = []

    # Visualizations if output_dir specified
    if output_dir:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        apply_style()

        # 1. Full-width Price Series and Difference
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
        roll_mean = train_series.rolling(window=20).mean()
        roll_std = train_series.rolling(window=20).std()

        axes[0].plot(train_series.index, train_series.values, label=f"Train {target_col} Price ({unit})", color="#1e40af", lw=1.6)
        axes[0].plot(roll_mean.index, roll_mean.values, label="20-day Rolling Mean", color="#f59e0b", lw=1.4)
        axes[0].fill_between(roll_mean.index, roll_mean - 2 * roll_std, roll_mean + 2 * roll_std, color="#f59e0b", alpha=0.15, label="20-day ±2σ Band")
        axes[0].set_title(f"{ticker} Train Partition: Historical {target_col} Price (ADF p-value: {orig_adf.p_value:.4f})", fontsize=12, fontweight="bold")
        axes[0].set_ylabel(f"Price ({unit})")
        axes[0].legend(loc="upper left")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(diff1_series.index, diff1_series.values, label=f"1st Difference Δ{target_col}", color="#059669", lw=1.2)
        axes[1].axhline(0, color="#6b7280", linestyle="--", alpha=0.7)
        axes[1].set_title(f"{ticker} Train Partition: 1st Differenced Series Δ{target_col} (ADF p-value: {diff_adf.p_value:.4e})", fontsize=12, fontweight="bold")
        axes[1].set_ylabel(f"Δ Price ({unit})")
        axes[1].set_xlabel("Date")
        axes[1].legend(loc="upper left")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        p1 = out_p / "eda_train_series_and_diff.png"
        save_figure(fig, p1)
        fig_paths.append(str(p1))
        plt.close(fig)

        # 2. ACF & PACF Analysis (Full-width horizontal stacked plots, no cramped 2-column grid)
        autocorr = acf_pacf_report(diff1_series, nlags=40)
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        ci = 1.96 / np.sqrt(len(diff1_series))

        markerline, stemlines, baseline = axes[0].stem(autocorr.lags, autocorr.acf_values, linefmt="b-", markerfmt="bo", basefmt="k-")
        plt.setp(stemlines, color="#2563eb", linewidth=1.2)
        plt.setp(markerline, color="#2563eb", markersize=4)
        axes[0].axhspan(-ci, ci, alpha=0.2, color="#3b82f6", label="95% Confidence Band")
        axes[0].set_title(f"ACF of 1st Differenced {target_col} (Full Width)", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Lag (Days)")
        axes[0].set_ylabel("Autocorrelation")
        axes[0].legend(loc="upper right")
        axes[0].grid(True, alpha=0.3)

        markerline, stemlines, baseline = axes[1].stem(autocorr.lags, autocorr.pacf_values, linefmt="g-", markerfmt="go", basefmt="k-")
        plt.setp(stemlines, color="#059669", linewidth=1.2)
        plt.setp(markerline, color="#059669", markersize=4)
        axes[1].axhspan(-ci, ci, alpha=0.2, color="#10b981", label="95% Confidence Band")
        axes[1].set_title(f"PACF of 1st Differenced {target_col} (Full Width)", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Lag (Days)")
        axes[1].set_ylabel("Partial Autocorrelation")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        p2 = out_p / "eda_acf_pacf.png"
        save_figure(fig, p2)
        fig_paths.append(str(p2))
        plt.close(fig)

        # 3. Distribution and Boxplot (Full-width horizontal stacked plots, no cramped 2-column grid)
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        axes[0].hist(train_series.values, bins=40, density=True, color="#3b82f6", alpha=0.6, edgecolor="white", label="Histogram")
        kde_x = np.linspace(train_series.min(), train_series.max(), 200)
        kde = stats.gaussian_kde(train_series.values)
        axes[0].plot(kde_x, kde(kde_x), color="#1d4ed8", lw=2, label="KDE")
        axes[0].set_title(f"{ticker} Train {target_col} Price Distribution (Full Width)", fontsize=11, fontweight="bold")
        axes[0].set_xlabel(f"Price ({unit})")
        axes[0].set_ylabel("Density")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].hist(diff1_series.values, bins=40, density=True, color="#10b981", alpha=0.6, edgecolor="white", label="Histogram")
        kde_diff_x = np.linspace(diff1_series.min(), diff1_series.max(), 200)
        kde_diff = stats.gaussian_kde(diff1_series.values)
        axes[1].plot(kde_diff_x, kde_diff(kde_diff_x), color="#047857", lw=2, label="KDE")
        axes[1].set_title(f"{ticker} 1st Differenced Δ{target_col} Distribution (Full Width)", fontsize=11, fontweight="bold")
        axes[1].set_xlabel(f"Δ Price ({unit})")
        axes[1].set_ylabel("Density")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        p3 = out_p / "eda_distribution.png"
        save_figure(fig, p3)
        fig_paths.append(str(p3))
        plt.close(fig)

        # 4. Timeline Split Visualization (Train / Val / Test)
        fig, ax = plt.subplots(figsize=(14, 3.5))
        dates = df.index
        t_start, t_end = manifest.train_indices
        v_start, v_end = manifest.val_indices
        te_start, te_end = manifest.test_indices

        ax.barh(0, t_end - t_start, left=t_start, height=0.5, color="#2563eb", label=f"Train 70% ({t_end - t_start} sessions: {manifest.train_dates[0]} → {manifest.train_dates[1]})")
        ax.barh(0, v_end - v_start, left=v_start, height=0.5, color="#f59e0b", label=f"Val 15% ({v_end - v_start} sessions: {manifest.val_dates[0]} → {manifest.val_dates[1]})")
        ax.barh(0, te_end - te_start, left=te_start, height=0.5, color="#10b981", label=f"Test 15% ({te_end - te_start} sessions: {manifest.test_dates[0]} → {manifest.test_dates[1]})")

        ax.axvline(v_start, color="#d97706", linestyle="--", lw=1.5)
        ax.axvline(te_start, color="#059669", linestyle="--", lw=1.5)

        ax.set_yticks([])
        ax.set_xlim(0, len(df))
        ax.set_xlabel("Trading Session Index (Strict Chronological Time-based Split - No Shuffle)", fontsize=11, fontweight="bold")
        ax.set_title(f"{ticker} Time-Series Partition Timeline (Zero Data Leakage Boundary Lock)", fontsize=12, fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=True)

        fig.tight_layout()
        p4 = out_p / "eda_split_timeline.png"
        save_figure(fig, p4)
        fig_paths.append(str(p4))
        plt.close(fig)

        # 5. Price Trend with Moving Averages (MA20, MA50, MA200) & Volume
        fig, (ax_p, ax_v) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        full_close = df[target_col]
        ma20 = full_close.rolling(20).mean()
        ma50 = full_close.rolling(50).mean()
        ma200 = full_close.rolling(200).mean()

        # Shading regions
        val_start_dt = pd.to_datetime(manifest.val_dates[0])
        test_start_dt = pd.to_datetime(manifest.test_dates[0])
        ax_p.axvspan(df.index[0], val_start_dt, color="#3b82f6", alpha=0.08, label="Train Partition")
        ax_p.axvspan(val_start_dt, test_start_dt, color="#f59e0b", alpha=0.10, label="Validation Partition")
        ax_p.axvspan(test_start_dt, df.index[-1], color="#10b981", alpha=0.10, label="Test Partition")

        ax_p.plot(df.index, full_close, color="#1e293b", lw=1.2, label=f"{ticker} {target_col}")
        ax_p.plot(df.index, ma20, color="#f59e0b", lw=1.2, label="MA-20 (Fast Trend)")
        ax_p.plot(df.index, ma50, color="#8b5cf6", lw=1.4, label="MA-50 (Medium Trend)")
        ax_p.plot(df.index, ma200, color="#ef4444", lw=1.6, label="MA-200 (Long Trend)")

        ax_p.set_title(f"{ticker} Historical Stock Price with Moving Averages across Splits", fontsize=12, fontweight="bold")
        ax_p.set_ylabel(f"Price ({unit})")
        ax_p.legend(loc="upper left")
        ax_p.grid(True, alpha=0.3)

        if "Volume" in df.columns:
            vol = df["Volume"]
            ax_v.bar(df.index, vol / 1e6, color="#64748b", width=1.0, alpha=0.7)
            ax_v.set_ylabel("Vol (M shares)")
            ax_v.grid(True, alpha=0.3)
        ax_v.set_xlabel("Date")

        fig.tight_layout()
        p5 = out_p / "eda_price_volume_ma.png"
        save_figure(fig, p5)
        fig_paths.append(str(p5))
        plt.close(fig)

        # 6. Multi-Lag Scatter Correlations (t vs t-1, t-5, t-10, t-20) - Full-width horizontal stacked
        fig, axes = plt.subplots(4, 1, figsize=(14, 14))
        lags = [1, 5, 10, 20]
        axes_flat = axes.ravel()

        for idx, lag in enumerate(lags):
            ax = axes_flat[idx]
            y_orig = train_series.iloc[lag:].values
            x_lag = train_series.iloc[:-lag].values
            corr_val = np.corrcoef(x_lag, y_orig)[0, 1]

            ax.scatter(x_lag, y_orig, alpha=0.4, color="#2563eb", s=18, edgecolors="none")
            m, b_intercept = np.polyfit(x_lag, y_orig, 1)
            x_line = np.linspace(x_lag.min(), x_lag.max(), 100)
            ax.plot(x_line, m * x_line + b_intercept, color="#ef4444", lw=1.8, label=f"Trend (r = {corr_val:.4f})")

            ax.set_title(f"{ticker} Train: Close(t) vs Close(t - {lag}) [Lag {lag} day{'s' if lag > 1 else ''}]", fontsize=11, fontweight="bold")
            ax.set_xlabel(f"Close(t - {lag}) [{unit}]")
            ax.set_ylabel(f"Close(t) [{unit}]")
            ax.legend(loc="upper left")
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        p6 = out_p / "eda_lag_scatter.png"
        save_figure(fig, p6)
        fig_paths.append(str(p6))
        plt.close(fig)
        fig_paths.extend(_plot_train_diagnostics(train_series, out_p))

    report = EDAReport(
        original_adf=orig_adf,
        diff1_adf=diff_adf,
        train_dates=manifest.train_dates,
        n_train=len(train_series),
        descriptive_stats=desc,
        figures_generated=fig_paths
    )

    if output_dir:
        json_path = Path(output_dir) / "eda_summary.json"
        write_json(json_path, report.to_dict())
        logger.info("Saved EDA report summary to %s", relpath_str(json_path))

    return report
