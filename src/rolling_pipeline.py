"""Run the configured rolling experiment in separate prepare, train and test stages."""

import argparse
from dataclasses import replace
import fcntl
from pathlib import Path
import re
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.datasets.collection import load_snapshot
from src.datasets.scaling import ScalerState
from src.datasets.schema import SplitManifest
from src.datasets.splitting import lock_split, select_fold
from src.datasets.validation import validate_prices
from src.datasets.windows import make_windows
from src.evaluation.plots import plot_loss_curves, plot_residual_distribution, plot_test_actual_vs_predicted_series
from src.models.factory import build_model
from src.pipeline import run_eda, run_multistep_validation, run_preprocess, run_test_evaluation, run_tuning_all
from src.predict.alignment import assert_common_cohort
from src.predict.forecaster import evaluate_model, forecast_direct, score_predictions
from src.training.checkpoint import load_checkpoint
from src.training.final import build_selected_model, fit_selected
from src.training.runtime import select_device
from src.training.tuning import BudgetGuard, StudyResult, lock_selection_manifest, run_study
from src.utils.config import load_config
from src.utils.errors import ConfigError, StockVisionError
from src.utils.io import read_json, sha256_file, write_json
from src.utils.provenance import create_run
from src.utils.seed import set_global_seed


FAMILIES = {"lstm": "LSTM", "cnn": "CNN", "bilstm": "BiLSTM"}
STUDY_NAMES = {f"{family}_{mode}" for family in FAMILIES for mode in ("single", "direct5")}
H1_STUDY_NAMES = tuple(f"{family}_{target}" for family in FAMILIES for target in ("close", "delta"))
EXPERIMENT_STUDIES = {
    "h5": tuple(sorted(STUDY_NAMES)),
    "h1": H1_STUDY_NAMES,
    "h1-logreturn": ("lstm_delta", "lstm_logreturn"),
}
H1_TARGET_LABELS = {"close": "Close", "delta": "DeltaClose", "logreturn": "LogReturn"}
PREPARED_INPUTS = ("data/cleaned.csv", "data/split_manifest.json", "preprocessing/scaler.json")
COMMON_TRAIN_REPORTS = (
    "models/selection_manifest.json",
    "metrics/train_scores.json",
    "metrics/train_scores.csv",
    "metrics/val_scores.json",
    "metrics/val_scores.csv",
)
TEST_REPORTS = ("metrics/test_scores.json", "metrics/test_scores.csv")


def _train_reports(study_names):
    return (
        *COMMON_TRAIN_REPORTS,
        *(f"metrics/{name}_fit.json" for name in study_names),
        *(f"tuning/{name}_trials.jsonl" for name in study_names),
    )


def _digest_files(directory: Path, filenames) -> dict[str, str]:
    return {name: sha256_file(directory / name) for name in filenames}


def _verify_files(directory: Path, hashes: dict[str, str]) -> None:
    for name, digest in hashes.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256_file(path) != digest:
            raise ConfigError(f"File does not match its locked checksum: {path}")


def _prepare(cfg, df, root: Path, identity: dict, calendar: str) -> None:
    quality = validate_prices(df, cfg.data, exchange_calendar=calendar)
    write_json(root / "data_quality.json", {
        "summary": quality.summary,
        "missing_by_column": df.isna().sum().to_dict(),
        "issues": quality.issues.to_dict("records"),
    })
    if not quality.is_clean or quality.summary.get("missing_session_count", 0) or quality.summary.get("unexpected_session_count", 0):
        raise ConfigError(f"Snapshot quality check failed. See {root / 'data_quality.json'}.")

    ratios = (cfg.data.train_ratio, cfg.data.val_ratio, cfg.data.test_ratio)
    folds = {}
    for name, bounds in cfg.rolling_eda.folds.items():
        print(f"Preparing {name}", flush=True)
        ctx = create_run(root, f"{name}-prepare-{uuid4().hex[:8]}")
        prices = select_fold(df, *bounds)
        manifest = lock_split(prices.index, ratios, min_samples_per_split=cfg.data.lookback + cfg.data.horizon)
        run_eda(cfg, prices, manifest, ctx)
        train, val, test, scaler = run_preprocess(cfg, prices, manifest, ctx)
        folds[name] = {"directory": ctx.run_id, "checksums": _digest_files(ctx.run_dir, PREPARED_INPUTS)}
        counts = {f"horizon_{cfg.data.horizon}": {"train": len(train), "val": len(val), "test": len(test)}}
        if cfg.data.horizon != 1:
            counts["horizon_1"] = {
                split: len(_windows(cfg, prices, manifest, scaler, split, 1))
                for split in ("train", "val", "test")
            }
        write_json(ctx.data_dir / "window_counts.json", counts)
    write_json(root / "prepared.json", {"identity": identity, "folds": folds})


def _windows(cfg, prices, manifest, scaler, split, horizon):
    scaled = scaler.transform(prices[cfg.data.target_col].to_numpy())
    return make_windows(scaled, prices.index, manifest, split, cfg.data.lookback, horizon)


def _load_prepared(root: Path, fold: dict):
    directory = root / fold["directory"]
    if set(fold["checksums"]) != set(PREPARED_INPUTS):
        raise ConfigError(f"Prepared input checksum set is incomplete: {directory}")
    _verify_files(directory, fold["checksums"])
    prices = pd.read_csv(directory / PREPARED_INPUTS[0], index_col="Date", parse_dates=True, float_precision="round_trip")
    manifest = SplitManifest.from_dict(read_json(directory / PREPARED_INPUTS[1]))
    scaler = ScalerState.from_json(directory / PREPARED_INPUTS[2])
    if (scaler.n_train, scaler.fit_range) != (manifest.train_count, manifest.train_dates):
        raise ConfigError(f"Scaler does not match the train split: {directory}")
    return prices, manifest, scaler


def _write_scores(ctx, split: str, results, *, write_predictions: bool = False) -> None:
    assert_common_cohort([result.predictions_df for result in results.values()])
    for result in results.values():
        if result.split != split:
            raise ConfigError(f"Unexpected evaluation split: {result.split}")
        if write_predictions:
            result.predictions_df.to_csv(ctx.predictions_dir / f"{split}_{result.model_name}.csv", index=False)
    write_json(ctx.metrics_dir / f"{split}_scores.json", {
        name: {**result.to_dict(), **_h1_bias(result)}
        for name, result in results.items()
    })
    pd.DataFrame([
        {"model": name, "horizon_step": step, **metrics.to_dict(), **_h1_bias(result)}
        for name, result in results.items()
        for step, metrics in result.metrics.items()
    ]).to_csv(ctx.metrics_dir / f"{split}_scores.csv", index=False)


def _h1_bias(result):
    if result.y_true_usd.shape[1] != 1:
        return {}
    return {"bias_usd": float((result.y_true_usd - result.y_pred_usd).mean())}


def _h1_targets(windows, target, scaler):
    if target == "delta":
        return replace(windows, Y=windows.Y - windows.X[:, -1, :])
    if target == "logreturn":
        origin = scaler.inverse_transform(windows.X[:, -1, :])
        close = scaler.inverse_transform(windows.Y)
        if np.any(origin <= 0) or np.any(close <= 0):
            raise ConfigError("Log-return requires positive Close prices.")
        return replace(windows, Y=np.log(close / origin))
    return windows


def _score_h1(cfg, train, windows, scaler, train_close, final):
    lr = build_model("lr", cfg).fit(train.X, train.Y)
    arima = build_model("arima", cfg).fit(scaler.transform(train_close.to_numpy()))
    results = {
        name: evaluate_model(model, windows, scaler, name, forecast_method="baseline")
        for name, model in (("LinearRegression", lr), ("ARIMA(5,1,0)", arima))
    }
    origin = windows.X[:, -1, :]
    results["LastClose"] = score_predictions(windows, scaler, "LastClose", origin, "baseline")
    device = select_device(cfg.training.device)
    for key, study in final.items():
        family, target = key.split("_", 1)
        model = build_selected_model(study, horizon=1)
        load_checkpoint(study.best_checkpoint_path, model)
        predictions = forecast_direct(model, windows.X, device=device)
        if target == "delta":
            predictions = origin + predictions
        elif target == "logreturn":
            with np.errstate(over="ignore", invalid="ignore"):
                close_usd = scaler.inverse_transform(origin) * np.exp(predictions)
                predictions = scaler.transform(close_usd)
            if not np.isfinite(predictions).all() or np.any(close_usd <= 0):
                raise ConfigError(f"Invalid Close reconstructed from {key} predictions.")
        name = f"{FAMILIES[family]}_{H1_TARGET_LABELS[target]}"
        results[name] = score_predictions(windows, scaler, name, predictions, "direct")
    return results


def _plot_h1(ctx, split, results):
    reference = results["LastClose"]
    plot_test_actual_vs_predicted_series(
        reference.predictions_df["target_date"].tolist(), reference.y_true_usd[:, 0],
        {name: result.y_pred_usd[:, 0] for name, result in results.items()},
        ctx.plots_dir / f"{split}_h1_actual_vs_predicted.png",
        title=f"NVDA {split} — Actual vs predicted Close (USD)",
    )
    plot_residual_distribution(
        {name: result.y_true_usd - result.y_pred_usd for name, result in results.items()},
        ctx.plots_dir / f"{split}_h1_residuals.png",
        title=f"NVDA {split} — H1 forecast residuals (USD)",
    )


def _score_train(cfg, train, scaler, train_close, final):
    lr = build_model("lr", cfg).fit(train.X, train.Y)
    arima = build_model("arima", cfg).fit(scaler.transform(train_close.to_numpy()))
    results = {
        name: evaluate_model(model, train, scaler, name, forecast_method="baseline")
        for name, model in (("LinearRegression", lr), ("ARIMA(5,1,0)", arima))
    }
    for key, study in final.items():
        family, mode = key.split("_", 1)
        recursive = mode == "single"
        model = build_selected_model(study, 1 if recursive else train.horizon)
        load_checkpoint(study.best_checkpoint_path, model)
        name = f"{FAMILIES[family]}_{'Recursive' if recursive else 'Direct'}"
        results[name] = evaluate_model(
            model, train, scaler, name, forecast_method="recursive" if recursive else "direct",
        )
    return results


def _train_fold(cfg, root: Path, name: str, inputs: dict, trials: int, experiment: str) -> dict:
    h1 = experiment != "h5"
    study_names = EXPERIMENT_STUDIES[experiment]
    prices, manifest, scaler = _load_prepared(root, inputs)
    start, end = manifest.train_indices
    train_close = prices[cfg.data.target_col].iloc[start:end]
    windows = {
        horizon: tuple(_windows(cfg, prices, manifest, scaler, split, horizon) for split in ("train", "val"))
        for horizon in dict.fromkeys((1, cfg.data.horizon))
    }
    train5, val5 = windows[cfg.data.horizon]
    ctx = create_run(root, f"{name}-train-{uuid4().hex[:8]}")
    set_global_seed(cfg.training.random_seed)
    if h1:
        budget = BudgetGuard(max_trials_per_study=trials, max_total_trials=40, max_total_epochs=2000)
        model_windows = {
            key: tuple(_h1_targets(ws, key.split("_", 1)[1], scaler) for ws in windows[1])
            for key in study_names
        }
        studies = {}
        for key, (train, val) in model_windows.items():
            set_global_seed(cfg.training.random_seed)
            studies[key] = run_study(key, train, val, cfg, ctx, budget_guard=budget, n_trials=trials)
        lock_selection_manifest(studies, ctx)
    else:
        studies, _ = run_tuning_all(cfg, *windows[1], train5, val5, ctx, n_trials=trials)
        model_windows = {
            key: windows[1 if key.endswith("_single") else cfg.data.horizon] for key in studies
        }
    final, checkpoints = {}, {}
    for key, study in studies.items():
        train, val = model_windows[key]
        final[key], history = fit_selected(study, train, val, cfg.training, ctx)
        write_json(ctx.metrics_dir / f"{key}_fit.json", {
            **history.to_dict(), "train_windows": len(train), "validation_windows": len(val),
            "horizon": train.horizon, "best_params": study.best_params,
        })
        plot_loss_curves(
            history.train_loss_history, history.val_loss_history, f"{name} · {key}",
            ctx.plots_dir / f"{key}_loss.png", best_epoch=history.best_epoch,
        )
        checkpoint = Path(final[key].best_checkpoint_path)
        checkpoints[key] = {
            **final[key].to_dict(), "file": checkpoint.name,
            "checksum": sha256_file(checkpoint),
        }
    if set(checkpoints) != set(study_names):
        raise ConfigError(f"Final model set is incomplete for {name}.")
    if h1:
        train, val = windows[1]
        for cohort in (train, val):
            results = _score_h1(cfg, train, cohort, scaler, train_close, final)
            _write_scores(ctx, cohort.split, results, write_predictions=True)
        _plot_h1(ctx, "val", results)
    else:
        _write_scores(ctx, "train", _score_train(cfg, train5, scaler, train_close, final), write_predictions=True)
        validation = run_multistep_validation(cfg, train5, val5, scaler, ctx, final, arima_train_close=train_close)
        _write_scores(ctx, "val", validation)
    return {
        "directory": ctx.run_id, "checkpoints": checkpoints,
        "report_checksums": _digest_files(ctx.run_dir, _train_reports(study_names)),
    }


def _load_final(root: Path, training: dict, study_names) -> dict[str, StudyResult]:
    if set(training["checkpoints"]) != set(study_names):
        raise ConfigError("Locked final manifest must contain the configured models.")
    run_dir = root / training["directory"]
    if set(training["report_checksums"]) != set(_train_reports(study_names)):
        raise ConfigError(f"Locked training report checksum set is incomplete: {run_dir}")
    _verify_files(run_dir, training["report_checksums"])
    directory = run_dir / "models"
    studies = {}
    for name, record in training["checkpoints"].items():
        _verify_files(directory, {record["file"]: record["checksum"]})
        studies[name] = StudyResult(
            name, record["best_trial_id"], record["best_val_mse"], record["best_params"],
            str(directory / record["file"]),
        )
    return studies


def _test_fold(cfg, root: Path, name: str, inputs: dict, studies: dict[str, StudyResult], h1: bool) -> dict:
    prices, manifest, scaler = _load_prepared(root, inputs)
    train, test = (_windows(cfg, prices, manifest, scaler, split, cfg.data.horizon) for split in ("train", "test"))
    start, end = manifest.train_indices
    ctx = create_run(root, f"{name}-test-{uuid4().hex[:8]}")
    train_close = prices[cfg.data.target_col].iloc[start:end]
    if h1:
        results = _score_h1(cfg, train, test, scaler, train_close, studies)
    else:
        results = run_test_evaluation(cfg, train, test, scaler, ctx, studies, arima_train_close=train_close)
    _write_scores(ctx, "test", results, write_predictions=h1)
    if h1:
        _plot_h1(ctx, "test", results)
    return {"directory": ctx.run_id, "report_checksums": _digest_files(ctx.run_dir, TEST_REPORTS)}


def _stage(root: Path, args, cfg, df, identity: dict) -> None:
    h1 = args.experiment != "h5"
    study_names = EXPERIMENT_STUDIES[args.experiment]
    prepared_path = root / "prepared.json"
    if args.stage == "prepare":
        if not prepared_path.exists():
            _prepare(cfg, df, root, identity, args.calendar)
        elif read_json(prepared_path)["identity"] != identity:
            raise ConfigError("Run already prepared with different inputs. Use a new run ID.")
        print(f"Prepared: {prepared_path}")
        return

    prepared = read_json(prepared_path)
    if prepared["identity"] != identity:
        raise ConfigError("Snapshot or configuration differs from prepare. Use the original inputs or a new run ID.")
    if set(prepared["folds"]) != set(cfg.rolling_eda.folds):
        raise ConfigError("Prepared fold set does not match the configuration.")
    prepared_hash = sha256_file(prepared_path)
    training_path = root / "training.json"
    if args.stage == "train":
        training = {"prepared_checksum": prepared_hash, "trials": args.trials, "device": cfg.training.device, "folds": {}}
        if training_path.exists():
            training = read_json(training_path)
            if (training["prepared_checksum"], training["trials"], training["device"]) != (
                prepared_hash, args.trials, cfg.training.device,
            ):
                raise ConfigError("Retry must use the same prepared inputs, trial budget and device.")
        for name, inputs in prepared["folds"].items():
            if name not in training["folds"]:
                print(f"Training {name}", flush=True)
                training["folds"][name] = _train_fold(cfg, root, name, inputs, args.trials, args.experiment)
                write_json(training_path, training)
            else:
                _load_prepared(root, inputs)
                _load_final(root, training["folds"][name], study_names)
        print(f"Training and validation complete: {training_path}")
        return

    training = read_json(training_path)
    if training["prepared_checksum"] != prepared_hash or set(training["folds"]) != set(prepared["folds"]):
        raise ConfigError("Test requires a complete training lock for every prepared fold.")
    # Verify all folds before producing any test outputs.
    final = {}
    for name, inputs in prepared["folds"].items():
        _load_prepared(root, inputs)
        final[name] = _load_final(root, training["folds"][name], study_names)
    test_path = root / "test.json"
    lock_hash = sha256_file(training_path)
    test = read_json(test_path) if test_path.exists() else {"training_checksum": lock_hash, "folds": {}}
    if test["training_checksum"] != lock_hash:
        raise ConfigError("Test results already exist for a different training lock.")
    for name, inputs in prepared["folds"].items():
        if name not in test["folds"]:
            print(f"Testing {name}", flush=True)
            test["folds"][name] = _test_fold(cfg, root, name, inputs, final[name], h1)
            write_json(test_path, test)
        else:
            completed = test["folds"][name]
            if set(completed["report_checksums"]) != set(TEST_REPORTS):
                raise ConfigError(f"Locked test report checksum set is incomplete for {name}.")
            _verify_files(root / completed["directory"], completed["report_checksums"])
    print(f"{'H1 comparison test' if h1 else 'Independent test'} complete: {test_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "test"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiment", choices=EXPERIMENT_STUDIES, default="h5")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--calendar", default="NASDAQ")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("--run-id must be a simple directory name (letters, digits, hyphens or underscores).")
    if not 1 <= args.trials <= 6:
        parser.error("--trials must be between 1 and 6 for the six-study budget.")
    try:
        cfg = load_config(args.config)
        if cfg.rolling_eda is None or cfg.data.horizon != 5:
            raise ConfigError("Rolling pipeline requires configured folds and horizon 5.")
        if args.device:
            cfg = replace(cfg, training=replace(cfg.training, device=args.device))
        df, snapshot = load_snapshot(cfg.rolling_eda.snapshot_id, root=cfg.data.cache_dir)
        identity = {
            "snapshot_id": snapshot.snapshot_id, "snapshot_checksum": snapshot.checksum_sha256,
            "config_checksum": sha256_file(args.config), "calendar": args.calendar,
        }
        if args.experiment != "h5":
            identity["experiment"] = args.experiment
            cfg = replace(cfg, data=replace(cfg.data, horizon=1))
        root = Path(cfg.outputs.runs_dir) / args.run_id
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".lock").open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ConfigError(f"Another stage is running for {args.run_id}.") from exc
            _stage(root, args, cfg, df, identity)
    except (StockVisionError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Pipeline error: {exc}\n")


if __name__ == "__main__":
    main()
