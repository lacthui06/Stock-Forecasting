"""Data quality auditing and validation for StockVision prices.

Implements F02, E02, and non-destructive quality reporting defined in DESIGN.md §5.7.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import pandas_market_calendars as market_calendars

from src.datasets.schema import QualityIssue, QualityReport
from src.utils.config import DataConfig
from src.utils.errors import SchemaMismatchError


REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]


def validate_prices(
    df: pd.DataFrame, cfg: DataConfig, *, exchange_calendar: str | None = None
) -> QualityReport:
    """Audit price dataset against quality rules and schema requirements without modifying data.

    Args:
        df: Input DataFrame with DatetimeIndex.
        cfg: DataConfig with expected target column.
        exchange_calendar: Optional exchange calendar for daily session coverage.

    Returns:
        QualityReport with DataFrame of issues, summary counts, and is_clean flag.
    """
    # 1. Schema check
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise SchemaMismatchError(f"Dataset lacks required price columns: {missing_cols}")

    issues: List[QualityIssue] = []

    # 2. DatetimeIndex check & chronological sorting
    if not isinstance(df.index, pd.DatetimeIndex):
        issues.append(QualityIssue(
            check="index_type",
            date="N/A",
            column="Index",
            value=str(type(df.index)),
            severity="error"
        ))
    else:
        if not df.index.is_monotonic_increasing:
            issues.append(QualityIssue(
                check="monotonic_index",
                date=str(df.index[0]),
                column="Index",
                value="Non-monotonic time order",
                severity="error"
            ))

    # 3. Duplicate dates check
    if df.index.duplicated().any():
        dups = df.index[df.index.duplicated(keep=False)]
        for date_val in dups.unique():
            dup_rows = df.loc[date_val]
            is_exact_dup = (dup_rows.iloc[0] == dup_rows.iloc[1]).all()
            severity = "warning" if is_exact_dup else "error"
            issues.append(QualityIssue(
                check="duplicate_date",
                date=str(date_val),
                column="Date",
                value="Exact duplicate" if is_exact_dup else "Different prices for same date",
                severity=severity
            ))

    # 4. Null & Non-finite checks
    for col in REQUIRED_COLS:
        null_mask = df[col].isna()
        if null_mask.any():
            for d in df.index[null_mask]:
                issues.append(QualityIssue(
                    check="missing_value",
                    date=str(d),
                    column=col,
                    value="NaN",
                    severity="error"
                ))

        # Check Inf / -Inf
        inf_mask = np.isinf(df[col].dropna())
        if inf_mask.any():
            for d in inf_mask.index[inf_mask]:
                issues.append(QualityIssue(
                    check="non_finite_value",
                    date=str(d),
                    column=col,
                    value=str(df.loc[d, col]),
                    severity="error"
                ))

    # 5. Domain logic: Close > 0, Volume >= 0
    invalid_close = df[df["Close"] <= 0]
    if not invalid_close.empty:
        for d, row in invalid_close.iterrows():
            issues.append(QualityIssue(
                check="non_positive_close",
                date=str(d),
                column="Close",
                value=float(row["Close"]),
                severity="error"
            ))

    invalid_vol = df[df["Volume"] < 0]
    if not invalid_vol.empty:
        for d, row in invalid_vol.iterrows():
            issues.append(QualityIssue(
                check="negative_volume",
                date=str(d),
                column="Volume",
                value=float(row["Volume"]),
                severity="error"
            ))

    # 6. OHLC Candle Consistency: Low <= min(Open, Close) <= max(Open, Close) <= High
    candle_mask = (df["Low"] > df["Open"]) | (df["Low"] > df["Close"]) | (df["High"] < df["Open"]) | (df["High"] < df["Close"])
    invalid_candles = df[candle_mask]
    if not invalid_candles.empty:
        for d, row in invalid_candles.iterrows():
            issues.append(QualityIssue(
                check="ohlc_logic_violation",
                date=str(d),
                column="OHLC",
                value=f"O:{row['Open']}, H:{row['High']}, L:{row['Low']}, C:{row['Close']}",
                severity="error"
            ))

    # 7. Statistical Outlier Detection (IQR on Close) -> info flag only
    close_s = df["Close"].dropna()
    if len(close_s) > 20:
        q25, q75 = np.percentile(close_s, [25, 75])
        iqr = q75 - q25
        lower_bound = q25 - 3.0 * iqr  # Extreme outliers
        upper_bound = q75 + 3.0 * iqr
        outliers = df[(df["Close"] < lower_bound) | (df["Close"] > upper_bound)]
        for d, row in outliers.iterrows():
            issues.append(QualityIssue(
                check="extreme_price_outlier",
                date=str(d),
                column="Close",
                value=float(row["Close"]),
                severity="info"
            ))

    expected_sessions = None
    if exchange_calendar and cfg.interval == "1d" and isinstance(df.index, pd.DatetimeIndex):
        calendar = market_calendars.get_calendar(exchange_calendar)
        observed = df.index.dropna()
        if len(observed):
            if observed.tz is not None:
                observed = observed.tz_convert(calendar.tz).tz_localize(None)
            # Snapshot timestamps are naive UTC converted from exchange midnight.
            observed = observed.normalize().unique()
            expected = calendar.valid_days(observed.min(), observed.max()).tz_localize(None)
            expected_sessions = len(expected)
            for check, dates in (
                ("missing_session", expected.difference(observed)),
                ("unexpected_session", observed.difference(expected)),
            ):
                for day in dates:
                    issues.append(QualityIssue(
                        check=check, date=day.date().isoformat(), column="Date",
                        value=exchange_calendar, severity="warning",
                    ))

    # Format into DataFrame and Summary
    if issues:
        issues_df = pd.DataFrame([
            {
                "check": iss.check,
                "date": iss.date,
                "column": iss.column,
                "value": iss.value,
                "severity": iss.severity
            }
            for iss in issues
        ])
        error_count = int((issues_df["severity"] == "error").sum())
        warning_count = int((issues_df["severity"] == "warning").sum())
        info_count = int((issues_df["severity"] == "info").sum())
    else:
        issues_df = pd.DataFrame(columns=["check", "date", "column", "value", "severity"])
        error_count = 0
        warning_count = 0
        info_count = 0

    summary = {
        "total_rows": len(df),
        "total_issues": len(issues),
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": info_count,
        "date_range": (str(df.index[0].date()), str(df.index[-1].date())) if not df.empty else ("N/A", "N/A"),
    }

    if expected_sessions is not None:
        summary["expected_sessions"] = expected_sessions
        for check in ("missing_session", "unexpected_session"):
            summary[check + "_count"] = int(issues_df["check"].eq(check).sum())

    return QualityReport(
        issues=issues_df,
        summary=summary,
        is_clean=(error_count == 0)
    )
