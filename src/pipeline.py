"""Pipeline coordination and CLI entry points for StockVision.

Strictly follows clean architecture (L0 -> L5) and DD-02:
- Decouples execution stages: collection -> split -> eda -> preprocess -> training -> evaluation.
- All runs generate immutable outputs under outputs/runs/<run_id>/.
"""

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import torch

from src.datasets.cleaning import apply_policy, create_default_policy, save_policy
from src.datasets.collection import collect_snapshot, load_snapshot
from src.datasets.eda import run_eda as datasets_run_eda
from src.datasets.features import build_features
from src.datasets.scaling import ScalerState, fit_scaler
from src.datasets.schema import EDAReport, ReviewPolicy, Snapshot, SplitManifest
from src.datasets.splitting import assert_no_leak, lock_split, select_fold
from src.datasets.validation import validate_prices
from src.datasets.windows import WindowSet, make_windows
from src.evaluation.metrics import metrics_to_dataframe
from src.evaluation.plots import (
    plot_error_by_step,
    plot_loss_curves,
    plot_model_comparison_bar,
    plot_multistep_trajectories,
    plot_residual_distribution,
    plot_test_actual_vs_predicted_series,
)
from src.models.baselines import ArimaBaseline, LinearRegressionBaseline
from src.models.cnn import CNN1DForecaster
from src.models.factory import build_model
from src.models.lstm import LSTMForecaster
from src.predict.alignment import assert_common_cohort
from src.predict.forecaster import ForecastResult, evaluate_model, forecast_direct, forecast_recursive
from src.training.checkpoint import load_checkpoint
from src.training.tuning import BudgetGuard, StudyResult, StudyStore, lock_selection_manifest, run_study
from src.utils.config import AppConfig, load_config
from src.utils.errors import ConfigError
from src.utils.io import relpath_str, write_json
from src.utils.logging_utils import get_logger
from src.utils.provenance import RunContext, create_run
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


def run_collection(cfg: AppConfig, root: str = "data/raw") -> Tuple[pd.DataFrame, Snapshot]:
    """Stage 1: Collect immutable market snapshot and verify SHA256 checksum."""
    logger.info("Starting data collection for ticker '%s' (period='%s')", cfg.data.ticker, cfg.data.period)
    df, snapshot = collect_snapshot(cfg.data, root=root)
    logger.info("Collected %d candles from %s to %s", len(df), snapshot.actual_start, snapshot.actual_end)
    return df, snapshot


def run_split(cfg: AppConfig, df: pd.DataFrame) -> SplitManifest:
    """Stage 2: Validate prices and lock chronological SplitManifest before EDA (DD-04)."""
    logger.info("Validating prices and locking split boundaries (70/15/15)...")
    report = validate_prices(df, cfg.data)
    if not report.is_clean:
        logger.warning("Data quality issues flagged: %d issues", len(report.issues))
    else:
        logger.info("Data quality validation clean: 0 issues")

    ratios = (cfg.data.train_ratio, cfg.data.val_ratio, cfg.data.test_ratio)
    manifest = lock_split(df.index, ratios)
    logger.info(
        "Locked SplitManifest: Train=%d (%s->%s), Val=%d (%s->%s), Test=%d (%s->%s)",
        manifest.train_count, manifest.train_dates[0], manifest.train_dates[1],
        manifest.val_count, manifest.val_dates[0], manifest.val_dates[1],
        manifest.test_count, manifest.test_dates[0], manifest.test_dates[1]
    )
    return manifest


def run_eda(
    cfg: AppConfig,
    df: pd.DataFrame,
    manifest: SplitManifest,
    ctx: RunContext
) -> EDAReport:
    """Stage 3: Run EDA strictly on Train partition and save artifacts to run folder."""
    eda_dir = ctx.eda_dir
    logger.info("Executing EDA strictly on Train partition -> %s", relpath_str(eda_dir))
    report = datasets_run_eda(df, manifest, output_dir=eda_dir, target_col=cfg.data.target_col, ticker=cfg.data.ticker)

    # Save default approved review policy for reproducibility (DD-04)
    policy = create_default_policy(findings_hash=manifest.manifest_hash, approved=True, action="no_op")
    save_policy(policy, eda_dir / "approved_policy.yaml")

    return report


def run_preprocess(
    cfg: AppConfig,
    df: pd.DataFrame,
    manifest: SplitManifest,
    ctx: RunContext,
    policy: Optional[ReviewPolicy] = None
) -> Tuple[WindowSet, WindowSet, WindowSet, ScalerState]:
    """Stage 4: Apply cleaning policy, fit scaler strictly on Train, and build sliding windows."""
    data_dir = ctx.data_dir
    prep_dir = ctx.preprocessing_dir

    if policy is None:
        policy = create_default_policy(findings_hash=manifest.manifest_hash, approved=True, action="no_op")

    cleaned_df, change_log = apply_policy(df, policy, manifest)

    # Save data artifacts
    cleaned_csv_path = data_dir / "cleaned.csv"
    cleaned_df.to_csv(cleaned_csv_path)
    write_json(data_dir / "split_manifest.json", manifest.to_dict())
    if not change_log.empty:
        change_log.to_csv(data_dir / "cleaning_change_log.csv")

    # Extract causal features
    feats = build_features(cleaned_df, target_col=cfg.data.target_col)
    write_json(data_dir / "feature_spec.json", {
        "features": list(feats.columns),
        "target": cfg.data.target_col,
        "dtype": "float32",
        "causal": True
    })

    # Fit scaler strictly on Train
    t_start, t_end = manifest.train_indices
    train_close = feats[cfg.data.target_col].iloc[t_start:t_end]
    train_idx = feats.index[t_start:t_end]

    scaler = fit_scaler(train_close, train_idx, manifest)
    scaler.to_json(prep_dir / "scaler.json")

    # Scale series
    scaled_series = scaler.transform(feats[cfg.data.target_col].values)

    # Build windows
    train_ws = make_windows(scaled_series, feats.index, manifest, "train", cfg.data.lookback, cfg.data.horizon)
    val_ws = make_windows(scaled_series, feats.index, manifest, "val", cfg.data.lookback, cfg.data.horizon)
    test_ws = make_windows(scaled_series, feats.index, manifest, "test", cfg.data.lookback, cfg.data.horizon)

    logger.info("Preprocessing complete: Train=%d, Val=%d, Test=%d windows", len(train_ws), len(val_ws), len(test_ws))
    return train_ws, val_ws, test_ws, scaler


def prepare_configured_fold(
    cfg: AppConfig, df: pd.DataFrame, fold_name: str, ctx: RunContext
) -> Tuple[pd.DataFrame, SplitManifest]:
    """Select a configured fold and record its source before processing."""
    if cfg.rolling_eda is None or fold_name not in cfg.rolling_eda.folds:
        raise ConfigError(f"Unknown configured fold: {fold_name}")
    fold_df = select_fold(df, *cfg.rolling_eda.folds[fold_name])
    manifest = run_split(cfg, fold_df)
    write_json(ctx.data_dir / "fold_source.json", {
        "fold": fold_name, "snapshot_id": cfg.rolling_eda.snapshot_id,
    })
    return fold_df, manifest


def run_fold_eda(cfg: AppConfig, df: pd.DataFrame, fold_name: str, ctx: RunContext):
    """Run one configured fold and save its split, EDA and train-fitted scaler."""
    fold_df, manifest = prepare_configured_fold(cfg, df, fold_name, ctx)
    report = run_eda(cfg, fold_df, manifest, ctx)
    windows = run_preprocess(cfg, fold_df, manifest, ctx)
    return manifest, report, windows


def run_baseline_validation(
    cfg: AppConfig,
    train_ws: WindowSet,
    val_ws: WindowSet,
    scaler: ScalerState,
    ctx: RunContext,
    *,
    arima_train_close: Optional[pd.Series] = None,
) -> Tuple[ForecastResult, ForecastResult]:
    """Stage 5: Train and evaluate baseline models (Linear Regression & ARIMA) on Validation set.
    
    Adheres strictly to DD-11: Test partition is never accessed during baseline benchmarking.
    Pass unscaled train Close to fit ARIMA on every train session.
    """
    if arima_train_close is not None and (
        len(arima_train_close) != scaler.n_train
        or arima_train_close.empty
        or tuple(str(timestamp.date()) for timestamp in arima_train_close.index[[0, -1]]) != scaler.fit_range
    ):
        raise ConfigError("ARIMA train prices must match the scaler's fit count and date range.")
    logger.info("Stage 5: Benchmarking baselines (Linear Regression & ARIMA) on Validation partition...")
    pred_dir = ctx.predictions_dir
    rep_dir = ctx.metrics_dir

    # 1. Fit & Evaluate Linear Regression
    lr = LinearRegressionBaseline(lookback=cfg.data.lookback, horizon=cfg.data.horizon)
    lr.fit(train_ws.X, train_ws.Y)
    lr_result = evaluate_model(lr, val_ws, scaler, model_name="LinearRegression")

    # 2. Fit & Evaluate ARIMA(5,1,0)
    train_1d_scaled = (
        scaler.transform(arima_train_close.to_numpy()) if arima_train_close is not None
        else train_ws.X[:, -1, 0]
    )
    arima = ArimaBaseline(order=tuple(cfg.models.arima.order), horizon=cfg.data.horizon)
    arima.fit(train_1d_scaled)
    arima_result = evaluate_model(arima, val_ws, scaler, model_name="ARIMA(5,1,0)")

    # 3. Assert common evaluation cohort
    assert_common_cohort([lr_result.predictions_df, arima_result.predictions_df])

    # 4. Save prediction tables and metrics
    lr_csv = pred_dir / "val_predictions_linear_regression.csv"
    arima_csv = pred_dir / "val_predictions_arima.csv"
    lr_result.predictions_df.to_csv(lr_csv, index=False)
    arima_result.predictions_df.to_csv(arima_csv, index=False)

    summary = {
        "split": "val",
        "cohort_samples": len(val_ws),
        "horizon": cfg.data.horizon,
        "arima_train_sessions": len(train_1d_scaled),
        "models": {
            "LinearRegression": lr_result.to_dict()["metrics"],
            "ARIMA(5,1,0)": arima_result.to_dict()["metrics"],
        }
    }
    write_json(rep_dir / "baseline_validation_metrics.json", summary)

    logger.info("Saved baseline validation predictions to %s and %s", relpath_str(lr_csv), relpath_str(arima_csv))
    logger.info("Saved baseline metrics summary to %s", relpath_str(rep_dir / "baseline_validation_metrics.json"))

    return lr_result, arima_result


def run_tuning_all(
    cfg: AppConfig,
    train_ws_1: WindowSet,
    val_ws_1: WindowSet,
    train_ws_5: WindowSet,
    val_ws_5: WindowSet,
    ctx: RunContext,
    n_trials: int = 5,
    include_bilstm: bool = True,
) -> Tuple[Dict[str, StudyResult], Path]:
    """Stage 6: Execute hyperparameter optimization studies for all model variants under BudgetGuard (M6/M7).
    
    Runs studies:
    - lstm_single (H=1, used for recursive rollout)
    - cnn_single (H=1, used for recursive rollout)
    - lstm_direct5 (H=5, direct multi-output)
    - cnn_direct5 (H=5, direct multi-output)
    Optionally:
    - bilstm_single (H=1)
    - bilstm_direct5 (H=5)
    
    Locks selection_manifest.json upon completion.
    """
    logger.info("Stage 6: Running hyperparameter tuning across studies (n_trials=%d each)...", n_trials)

    bg = BudgetGuard(
        max_trials_per_study=n_trials,
        max_total_trials=40,
        max_total_epochs=2000,
    )

    studies: Dict[str, StudyResult] = {}

    # 1. Single-step models (H=1)
    studies["lstm_single"] = run_study(
        "lstm_single", train_ws_1, val_ws_1, cfg, ctx, budget_guard=bg, n_trials=n_trials,
    )
    studies["cnn_single"] = run_study(
        "cnn_single", train_ws_1, val_ws_1, cfg, ctx, budget_guard=bg, n_trials=n_trials,
    )
    if include_bilstm:
        studies["bilstm_single"] = run_study(
            "bilstm_single", train_ws_1, val_ws_1, cfg, ctx, budget_guard=bg, n_trials=n_trials,
        )

    # 2. Direct multi-output models (H=5)
    studies["lstm_direct5"] = run_study(
        "lstm_direct5", train_ws_5, val_ws_5, cfg, ctx, budget_guard=bg, n_trials=n_trials,
    )
    studies["cnn_direct5"] = run_study(
        "cnn_direct5", train_ws_5, val_ws_5, cfg, ctx, budget_guard=bg, n_trials=n_trials,
    )
    if include_bilstm:
        studies["bilstm_direct5"] = run_study(
            "bilstm_direct5", train_ws_5, val_ws_5, cfg, ctx, budget_guard=bg, n_trials=n_trials,
        )

    # 3. Lock selection manifest
    manifest_path = lock_selection_manifest(studies, ctx)
    logger.info("Stage 6 complete: Locked selection manifest with %d studies", len(studies))
    return studies, manifest_path


def run_multistep_validation(
    cfg: AppConfig,
    train_ws: WindowSet,
    val_ws: WindowSet,
    scaler: ScalerState,
    ctx: RunContext,
    studies: Dict[str, StudyResult],
    *,
    arima_train_close: Optional[pd.Series] = None,
) -> Dict[str, ForecastResult]:
    """Stage 7: Evaluate all candidate models (baselines, direct, and recursive) on common Validation cohort.
    
    Adheres strictly to DD-11:
    - Test partition remains locked.
    - All models evaluated on identical Validation origins and steps (184 windows x 5 steps).
    - Produces full-width horizontal plots (14 inches wide, 300 DPI, vertically stacked).
    """
    logger.info("Stage 7: Multi-Step Forecasting Benchmark on Validation set...")
    pred_dir = ctx.predictions_dir
    rep_dir = ctx.metrics_dir
    plot_dir = ctx.plots_dir

    results: Dict[str, ForecastResult] = {}

    # 1. Baselines
    lr = LinearRegressionBaseline(lookback=cfg.data.lookback, horizon=cfg.data.horizon)
    lr.fit(train_ws.X, train_ws.Y)
    results["LinearRegression"] = evaluate_model(lr, val_ws, scaler, "LinearRegression", forecast_method="baseline")

    train_1d_scaled = (
        scaler.transform(arima_train_close.to_numpy()) if arima_train_close is not None
        else train_ws.X[:, -1, 0]
    )
    arima = ArimaBaseline(order=tuple(cfg.models.arima.order), horizon=cfg.data.horizon)
    arima.fit(train_1d_scaled)
    results["ARIMA(5,1,0)"] = evaluate_model(arima, val_ws, scaler, "ARIMA(5,1,0)", forecast_method="baseline")

    # Helper to instantiate best model from study
    def load_best_model(study_name: str, horizon: int) -> torch.nn.Module:
        res = studies[study_name]
        p = res.best_params
        if "cnn" in study_name:
            m = CNN1DForecaster(
                input_dim=1,
                channels=p.get("channels", 64),
                kernel_size=p.get("kernel_size", 3),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
            )
        elif "bilstm" in study_name or "bi_lstm" in study_name:
            m = LSTMForecaster(
                input_dim=1,
                hidden_dim=p.get("hidden_dim", 64),
                num_layers=p.get("num_layers", 2),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
                bidirectional=True,
            )
        else:
            m = LSTMForecaster(
                input_dim=1,
                hidden_dim=p.get("hidden_dim", 64),
                num_layers=p.get("num_layers", 2),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
                bidirectional=False,
            )
        ckpt_path = Path(res.best_checkpoint_path)
        if not ckpt_path.is_absolute():
            ckpt_path = Path.cwd() / ckpt_path
        load_checkpoint(ckpt_path, m)
        return m

    # 2. Direct Models (H=5)
    if "lstm_direct5" in studies:
        lstm_d = load_best_model("lstm_direct5", horizon=val_ws.horizon)
        results["LSTM_Direct"] = evaluate_model(lstm_d, val_ws, scaler, "LSTM_Direct", forecast_method="direct")

    if "cnn_direct5" in studies:
        cnn_d = load_best_model("cnn_direct5", horizon=val_ws.horizon)
        results["CNN_Direct"] = evaluate_model(cnn_d, val_ws, scaler, "CNN_Direct", forecast_method="direct")

    if "bilstm_direct5" in studies:
        bilstm_d = load_best_model("bilstm_direct5", horizon=val_ws.horizon)
        results["BiLSTM_Direct"] = evaluate_model(bilstm_d, val_ws, scaler, "BiLSTM_Direct", forecast_method="direct")

    # 3. Recursive Models (H=1 rolled out 5 steps)
    if "lstm_single" in studies:
        lstm_s = load_best_model("lstm_single", horizon=1)
        results["LSTM_Recursive"] = evaluate_model(lstm_s, val_ws, scaler, "LSTM_Recursive", forecast_method="recursive")

    if "cnn_single" in studies:
        cnn_s = load_best_model("cnn_single", horizon=1)
        results["CNN_Recursive"] = evaluate_model(cnn_s, val_ws, scaler, "CNN_Recursive", forecast_method="recursive")

    if "bilstm_single" in studies:
        bilstm_s = load_best_model("bilstm_single", horizon=1)
        results["BiLSTM_Recursive"] = evaluate_model(bilstm_s, val_ws, scaler, "BiLSTM_Recursive", forecast_method="recursive")

    # 4. Assert common cohort across all comparative models (R-10)
    all_dfs = [res.predictions_df for res in results.values()]
    assert_common_cohort(all_dfs)

    # 5. Save all prediction CSVs
    for name, res in results.items():
        fname = f"val_predictions_{name.lower().replace('(', '_').replace(')', '_').replace(',', '_')}.csv"
        res.predictions_df.to_csv(pred_dir / fname, index=False)

    # 6. Build Master Comparison Tables
    comparison_rows = []
    step_rows = []
    residual_dict = {}
    pred_dict = {}

    for name, res in results.items():
        ov = res.overall_metrics
        # Count parameters
        p_count = 0
        if "Linear" in name:
            p_count = (val_ws.lookback + 1) * val_ws.horizon
        elif "ARIMA" in name:
            p_count = 5
        elif "BiLSTM" in name and "bilstm_direct5" in studies:
            s_name = "bilstm_direct5" if "Direct" in name else "bilstm_single"
            h_val = val_ws.horizon if "Direct" in name else 1
            p_count = load_best_model(s_name, h_val).count_parameters()
        elif "LSTM" in name and "lstm_direct5" in studies:
            s_name = "lstm_direct5" if "Direct" in name else "lstm_single"
            h_val = val_ws.horizon if "Direct" in name else 1
            p_count = load_best_model(s_name, h_val).count_parameters()
        elif "CNN" in name and "cnn_direct5" in studies:
            s_name = "cnn_direct5" if "Direct" in name else "cnn_single"
            h_val = val_ws.horizon if "Direct" in name else 1
            p_count = load_best_model(s_name, h_val).count_parameters()

        comparison_rows.append({
            "model_name": name,
            "forecast_method": res.forecast_method,
            "rmse": ov.rmse,
            "mae": ov.mae,
            "mape": ov.mape,
            "r2": ov.r2,
            "directional_accuracy": ov.directional_accuracy or 0.0,
            "params": p_count,
        })

        # Step breakdown
        for step_idx in range(1, val_ws.horizon + 1):
            s_key = f"step_{step_idx}"
            if s_key in res.metrics:
                sm = res.metrics[s_key]
                step_rows.append({
                    "model_name": name,
                    "forecast_method": res.forecast_method,
                    "step": step_idx,
                    "rmse": sm.rmse,
                    "mae": sm.mae,
                    "mape": sm.mape,
                    "r2": sm.r2,
                    "directional_accuracy": sm.directional_accuracy or 0.0,
                })

        pred_dict[name] = res.y_pred_usd
        residual_dict[name] = res.y_true_usd - res.y_pred_usd

    comparison_df = pd.DataFrame(comparison_rows)
    step_df = pd.DataFrame(step_rows)

    comparison_df.to_csv(rep_dir / "multistep_validation_comparison.csv", index=False)
    step_df.to_csv(rep_dir / "multistep_validation_by_step.csv", index=False)

    summary_json = {
        "split": "val",
        "cohort_samples": len(val_ws),
        "horizon": val_ws.horizon,
        "models": {name: res.to_dict()["metrics"] for name, res in results.items()},
    }
    write_json(rep_dir / "multistep_validation_summary.json", summary_json)

    # 7. Render full-width horizontal visual plots (14 inches wide, 300 DPI)
    origin_dates_str = [str(pd.Timestamp(d).date()) for d in val_ws.origin_date]
    actual_trajectories = scaler.inverse_transform(val_ws.Y)

    plot_multistep_trajectories(
        origins=origin_dates_str,
        actual_trajectories=actual_trajectories,
        predicted_dict=pred_dict,
        output_path=plot_dir / "val_multistep_trajectories.png",
        title="NVDA Multi-Step 5-Day Forecast Trajectories (Validation Cohort)",
    )

    plot_error_by_step(
        step_metrics_df=step_df,
        output_path=plot_dir / "val_error_progression_mae.png",
        metric="mae",
        title="NVDA Multi-Step MAE Error Growth Across Horizon (Step 1 -> 5)",
    )

    plot_error_by_step(
        step_metrics_df=step_df,
        output_path=plot_dir / "val_error_progression_rmse.png",
        metric="rmse",
        title="NVDA Multi-Step RMSE Error Growth Across Horizon (Step 1 -> 5)",
    )

    plot_model_comparison_bar(
        summary_df=comparison_df,
        output_path=plot_dir / "val_model_comparison_mae.png",
        metric="mae",
        title="NVDA Multi-Step Benchmark Comparison (Overall Validation MAE)",
    )

    plot_model_comparison_bar(
        summary_df=comparison_df,
        output_path=plot_dir / "val_model_comparison_rmse.png",
        metric="rmse",
        title="NVDA Multi-Step Benchmark Comparison (Overall Validation RMSE)",
    )

    plot_residual_distribution(
        residual_series_dict=residual_dict,
        output_path=plot_dir / "val_residual_error_distribution.png",
        title="NVDA Forecast Residual Error Distribution: e = (Actual - Predicted) in USD",
    )

    logger.info("Saved 6 publication-grade visual artifacts to %s", relpath_str(plot_dir))
    return results


def run_test_evaluation(
    cfg: AppConfig,
    train_ws: WindowSet,
    test_ws: WindowSet,
    scaler: ScalerState,
    ctx: RunContext,
    studies: Dict[str, StudyResult],
    *,
    arima_train_close: Optional[pd.Series] = None,
) -> Dict[str, ForecastResult]:
    """Milestone M8: Evaluate all final models on locked Test partition.
    
    Adheres strictly to Acceptance Criteria E07, E09:
    - Runs on independent Test split (185 sliding windows, N*H = 925 predictions).
    - Unifies common cohort across all comparative models.
    - Computes master results table in USD domain.
    - Generates 8 publication-grade full-width horizontal visual plots (14 inches wide, 300 DPI).
    - Records hardware environment and latency to runtime.json.
    """
    logger.info("Milestone M8: Executing final evaluation on independent Test partition (%d windows)...", len(test_ws))
    pred_dir = ctx.predictions_dir
    rep_dir = ctx.metrics_dir
    plot_dir = ctx.plots_dir

    results: Dict[str, ForecastResult] = {}
    time_records: Dict[str, float] = {}

    # Helper to instantiate best model from study
    def load_best_model(study_name: str, horizon: int) -> torch.nn.Module:
        res = studies[study_name]
        p = res.best_params
        if "cnn" in study_name:
            m = CNN1DForecaster(
                input_dim=1,
                channels=p.get("channels", 64),
                kernel_size=p.get("kernel_size", 3),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
            )
        elif "bilstm" in study_name or "bi_lstm" in study_name:
            m = LSTMForecaster(
                input_dim=1,
                hidden_dim=p.get("hidden_dim", 64),
                num_layers=p.get("num_layers", 2),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
                bidirectional=True,
            )
        else:
            m = LSTMForecaster(
                input_dim=1,
                hidden_dim=p.get("hidden_dim", 64),
                num_layers=p.get("num_layers", 2),
                dropout=p.get("dropout", 0.2),
                horizon=horizon,
                bidirectional=False,
            )
        ckpt_path = Path(res.best_checkpoint_path)
        if not ckpt_path.is_absolute():
            ckpt_path = Path.cwd() / ckpt_path
        load_checkpoint(ckpt_path, m)
        return m

    # 1. Baselines
    t0 = time.perf_counter()
    lr = LinearRegressionBaseline(lookback=cfg.data.lookback, horizon=cfg.data.horizon)
    lr.fit(train_ws.X, train_ws.Y)
    results["LinearRegression"] = evaluate_model(lr, test_ws, scaler, "LinearRegression", forecast_method="baseline")
    time_records["LinearRegression"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    train_1d_scaled = (
        scaler.transform(arima_train_close.to_numpy()) if arima_train_close is not None
        else train_ws.X[:, -1, 0]
    )
    arima = ArimaBaseline(order=tuple(cfg.models.arima.order), horizon=cfg.data.horizon)
    arima.fit(train_1d_scaled)
    results["ARIMA(5,1,0)"] = evaluate_model(arima, test_ws, scaler, "ARIMA(5,1,0)", forecast_method="baseline")
    time_records["ARIMA(5,1,0)"] = time.perf_counter() - t0

    # 2. Direct Models (H=5)
    if "lstm_direct5" in studies:
        t0 = time.perf_counter()
        lstm_d = load_best_model("lstm_direct5", horizon=test_ws.horizon)
        results["LSTM_Direct"] = evaluate_model(lstm_d, test_ws, scaler, "LSTM_Direct", forecast_method="direct")
        time_records["LSTM_Direct"] = time.perf_counter() - t0

    if "cnn_direct5" in studies:
        t0 = time.perf_counter()
        cnn_d = load_best_model("cnn_direct5", horizon=test_ws.horizon)
        results["CNN_Direct"] = evaluate_model(cnn_d, test_ws, scaler, "CNN_Direct", forecast_method="direct")
        time_records["CNN_Direct"] = time.perf_counter() - t0

    if "bilstm_direct5" in studies:
        t0 = time.perf_counter()
        bilstm_d = load_best_model("bilstm_direct5", horizon=test_ws.horizon)
        results["BiLSTM_Direct"] = evaluate_model(bilstm_d, test_ws, scaler, "BiLSTM_Direct", forecast_method="direct")
        time_records["BiLSTM_Direct"] = time.perf_counter() - t0

    # 3. Recursive Models (H=1 rolled out 5 steps)
    if "lstm_single" in studies:
        t0 = time.perf_counter()
        lstm_s = load_best_model("lstm_single", horizon=1)
        results["LSTM_Recursive"] = evaluate_model(lstm_s, test_ws, scaler, "LSTM_Recursive", forecast_method="recursive")
        time_records["LSTM_Recursive"] = time.perf_counter() - t0

    if "cnn_single" in studies:
        t0 = time.perf_counter()
        cnn_s = load_best_model("cnn_single", horizon=1)
        results["CNN_Recursive"] = evaluate_model(cnn_s, test_ws, scaler, "CNN_Recursive", forecast_method="recursive")
        time_records["CNN_Recursive"] = time.perf_counter() - t0

    if "bilstm_single" in studies:
        t0 = time.perf_counter()
        bilstm_s = load_best_model("bilstm_single", horizon=1)
        results["BiLSTM_Recursive"] = evaluate_model(bilstm_s, test_ws, scaler, "BiLSTM_Recursive", forecast_method="recursive")
        time_records["BiLSTM_Recursive"] = time.perf_counter() - t0

    # 4. Assert common cohort across all comparative models on Test split (R-10, E09)
    all_dfs = [res.predictions_df for res in results.values()]
    assert_common_cohort(all_dfs)

    # 5. Save all test prediction CSVs
    for name, res in results.items():
        fname = f"test_predictions_{name.lower().replace('(', '_').replace(')', '_').replace(',', '_')}.csv"
        res.predictions_df.to_csv(pred_dir / fname, index=False)

    # 6. Build Master Comparison Tables
    comparison_rows = []
    step_rows = []
    residual_dict = {}
    pred_dict = {}

    for name, res in results.items():
        ov = res.overall_metrics
        # Count parameters
        p_count = 0
        if "Linear" in name:
            p_count = (test_ws.lookback + 1) * test_ws.horizon
        elif "ARIMA" in name:
            p_count = 5
        elif "BiLSTM" in name and "bilstm_direct5" in studies:
            s_name = "bilstm_direct5" if "Direct" in name else "bilstm_single"
            h_val = test_ws.horizon if "Direct" in name else 1
            p_count = load_best_model(s_name, h_val).count_parameters()
        elif "LSTM" in name and "lstm_direct5" in studies:
            s_name = "lstm_direct5" if "Direct" in name else "lstm_single"
            h_val = test_ws.horizon if "Direct" in name else 1
            p_count = load_best_model(s_name, h_val).count_parameters()
        elif "CNN" in name and "cnn_direct5" in studies:
            s_name = "cnn_direct5" if "Direct" in name else "cnn_single"
            h_val = test_ws.horizon if "Direct" in name else 1
            p_count = load_best_model(s_name, h_val).count_parameters()

        comparison_rows.append({
            "model_name": name,
            "forecast_method": res.forecast_method,
            "rmse": ov.rmse,
            "mae": ov.mae,
            "mape": ov.mape,
            "r2": ov.r2,
            "directional_accuracy": ov.directional_accuracy or 0.0,
            "params": p_count,
            "inference_time_s": round(time_records.get(name, 0.0), 4),
        })

        for step_idx in range(1, test_ws.horizon + 1):
            s_key = f"step_{step_idx}"
            if s_key in res.metrics:
                sm = res.metrics[s_key]
                step_rows.append({
                    "model_name": name,
                    "forecast_method": res.forecast_method,
                    "step": step_idx,
                    "rmse": sm.rmse,
                    "mae": sm.mae,
                    "mape": sm.mape,
                    "r2": sm.r2,
                    "directional_accuracy": sm.directional_accuracy or 0.0,
                })

        pred_dict[name] = res.y_pred_usd
        residual_dict[name] = res.y_true_usd - res.y_pred_usd

    comparison_df = pd.DataFrame(comparison_rows)
    step_df = pd.DataFrame(step_rows)

    comparison_df.to_csv(rep_dir / "test_master_comparison.csv", index=False)
    step_df.to_csv(rep_dir / "test_step_breakdown.csv", index=False)

    summary_json = {
        "split": "test",
        "cohort_samples": len(test_ws),
        "horizon": test_ws.horizon,
        "models": {name: res.to_dict()["metrics"] for name, res in results.items()},
    }
    write_json(rep_dir / "test_evaluation_summary.json", summary_json)

    # 7. Render publication-grade visual plots (14 inches wide, 300 DPI)
    origin_dates_str = [str(pd.Timestamp(d).date()) for d in test_ws.origin_date]
    actual_trajectories = scaler.inverse_transform(test_ws.Y)

    # Trajectories fan
    plot_multistep_trajectories(
        origins=origin_dates_str,
        actual_trajectories=actual_trajectories,
        predicted_dict=pred_dict,
        output_path=plot_dir / "test_multistep_trajectories.png",
        title="NVDA Test Set Evaluation — Multi-Step 5-Day Forecast Trajectories",
    )

    # Error progression by step
    plot_error_by_step(
        step_metrics_df=step_df,
        output_path=plot_dir / "test_error_progression_mae.png",
        metric="mae",
        title="NVDA Test Set — Multi-Step MAE Error Growth Across Horizon (Step 1 -> 5)",
    )
    plot_error_by_step(
        step_metrics_df=step_df,
        output_path=plot_dir / "test_error_progression_rmse.png",
        metric="rmse",
        title="NVDA Test Set — Multi-Step RMSE Error Growth Across Horizon (Step 1 -> 5)",
    )

    # Comparison horizontal bars
    plot_model_comparison_bar(
        summary_df=comparison_df,
        output_path=plot_dir / "test_model_comparison_mae.png",
        metric="mae",
        title="NVDA Test Set Benchmark — Overall MAE (USD) [Lower is Better]",
    )
    plot_model_comparison_bar(
        summary_df=comparison_df,
        output_path=plot_dir / "test_model_comparison_rmse.png",
        metric="rmse",
        title="NVDA Test Set Benchmark — Overall RMSE (USD) [Lower is Better]",
    )

    # Residual distributions
    plot_residual_distribution(
        residual_series_dict=residual_dict,
        output_path=plot_dir / "test_residual_error_distribution.png",
        title="NVDA Test Set — Forecast Residual Error Distribution (USD)",
    )

    # Continuous actual vs predicted series overview (Step 1)
    actual_step1 = actual_trajectories[:, 0]
    pred_step1_dict = {name: arr[:, 0] for name, arr in pred_dict.items()}
    plot_test_actual_vs_predicted_series(
        dates=origin_dates_str,
        actual_series=actual_step1,
        predicted_dict=pred_step1_dict,
        output_path=plot_dir / "test_actual_vs_predicted_step1.png",
        title="NVDA Test Set Evaluation — Timeline Tracking (Step 1 Next-Day Close)",
        step_label="Step 1 (Day t+1)",
    )

    # Continuous actual vs predicted series overview (Step 5)
    actual_step5 = actual_trajectories[:, 4]
    pred_step5_dict = {name: arr[:, 4] for name, arr in pred_dict.items()}
    plot_test_actual_vs_predicted_series(
        dates=origin_dates_str,
        actual_series=actual_step5,
        predicted_dict=pred_step5_dict,
        output_path=plot_dir / "test_actual_vs_predicted_step5.png",
        title="NVDA Test Set Evaluation — Timeline Tracking (Step 5 Future Close)",
        step_label="Step 5 (Day t+5)",
    )

    # 8. Record runtime metadata
    from src.training.runtime import get_hardware_info
    runtime_info = {
        "hardware": get_hardware_info(),
        "test_windows": len(test_ws),
        "total_predictions": len(test_ws) * test_ws.horizon,
        "inference_durations_seconds": time_records,
    }
    write_json(ctx.run_dir / "runtime.json", runtime_info)

    logger.info("Saved Test evaluation artifacts and 8 publication visual charts to %s", relpath_str(plot_dir))
    return results


if __name__ == "__main__":
    from src.rolling_pipeline import main

    main()

