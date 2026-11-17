"""Unit tests for Optuna hyperparameter tuning, BudgetGuard, and StudyStore (Acceptance Criteria E10)."""

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets.windows import WindowSet
from src.training.tuning import BudgetGuard, StudyResult, StudyStore, TrialRecord, run_study
from src.utils.config import AppConfig, TrainingConfig
from src.utils.errors import BudgetExceededError, StockVisionError
from src.utils.provenance import create_run


def create_dummy_window_set(N=20, L=30, H=1, split="train"):
    """Helper to generate a small WindowSet for tuning tests."""
    base_date = datetime(2025, 1, 1)
    dates = [base_date + timedelta(days=i) for i in range(N)]
    origin_dates = pd.DatetimeIndex(dates)

    target_dates = np.empty((N, H), dtype=object)
    for i in range(N):
        for h in range(H):
            target_dates[i, h] = pd.Timestamp(dates[i] + timedelta(days=h + 1))

    X = np.random.uniform(0.1, 0.9, size=(N, L, 1)).astype(np.float32)
    Y = np.random.uniform(0.1, 0.9, size=(N, H)).astype(np.float32)
    origin_pos = np.arange(N, dtype=np.int64)

    return WindowSet(
        X=X,
        Y=Y,
        origin_pos=origin_pos,
        origin_date=origin_dates,
        target_dates=target_dates,
        split=split,
        lookback=L,
        horizon=H,
    )


def test_budget_guard_study_limit():
    """Verify BudgetGuard halts execution when trial budget per study is exhausted."""
    bg = BudgetGuard(max_trials_per_study=3, max_total_trials=10, max_total_epochs=100)

    # 3 trials allowed
    bg.check_can_run_trial("study_a")
    bg.record_trial_start("study_a")
    bg.check_can_run_trial("study_a")
    bg.record_trial_start("study_a")
    bg.check_can_run_trial("study_a")
    bg.record_trial_start("study_a")

    # 4th trial exceeds budget
    with pytest.raises(BudgetExceededError):
        bg.check_can_run_trial("study_a")


def test_budget_guard_total_epoch_limit():
    """Verify BudgetGuard halts execution when total epoch budget is exhausted."""
    bg = BudgetGuard(max_trials_per_study=10, max_total_trials=20, max_total_epochs=50)

    bg.check_can_run_trial("study_b")
    bg.record_trial_start("study_b")
    bg.record_trial_epochs(60)

    # Now total epochs = 60 >= 50
    with pytest.raises(BudgetExceededError):
        bg.check_can_run_trial("study_b")


def test_study_store_roundtrip(tmp_path: Path):
    """Verify StudyStore appends records to JSONL and correctly loads them."""
    jsonl_path = tmp_path / "test_trials.jsonl"
    store = StudyStore(jsonl_path)
    assert store.count_trials() == 0

    r1 = TrialRecord(
        trial_id=0,
        state="COMPLETE",
        params={"lr": 0.001, "hidden_dim": 64},
        objective_val_mse_scaled=0.0125,
        best_epoch=5,
        epochs_run=10,
        duration_s=1.2,
        checkpoint_path="models/trial_0.pt",
    )
    r2 = TrialRecord(
        trial_id=1,
        state="PRUNED",
        params={"lr": 0.01, "hidden_dim": 32},
        duration_s=0.5,
    )

    store.append_record(r1)
    store.append_record(r2)

    assert store.count_trials() == 2
    assert store.count_complete_trials() == 1

    loaded = store.load_records()
    assert len(loaded) == 2
    assert loaded[0].trial_id == 0
    assert loaded[0].state == "COMPLETE"
    assert loaded[0].objective_val_mse_scaled == 0.0125
    assert loaded[1].trial_id == 1
    assert loaded[1].state == "PRUNED"


def test_run_study_mini_study(tmp_path: Path):
    """Verify run_study completes, creates per-trial checkpoints, and logs JSONL."""
    torch.manual_seed(42)
    train_ws = create_dummy_window_set(N=16, L=20, H=1, split="train")
    val_ws = create_dummy_window_set(N=8, L=20, H=1, split="val")

    ctx = create_run(runs_base_dir=tmp_path / "runs", run_id="test_optuna_run")

    cfg = AppConfig(
        training=TrainingConfig(
            batch_size=8,
            epochs=3,  # Fast 3-epoch mini trials
            early_stopping_patience=2,
        )
    )

    res = run_study(
        name="lstm_single",
        train_ws=train_ws,
        val_ws=val_ws,
        cfg=cfg,
        ctx=ctx,
        n_trials=2,
        seed=42,
        device=torch.device("cpu"),
    )

    assert isinstance(res, StudyResult)
    assert res.study_name == "lstm_single"
    assert res.best_val_mse > 0.0
    assert len(res.trials) == 2
    assert "hidden_dim" in res.best_params
    assert "lr" in res.best_params

    # Verify JSONL log exists
    jsonl_file = ctx.tuning_dir / "lstm_single_trials.jsonl"
    assert jsonl_file.exists()

    # Verify best checkpoint exists
    best_ckpt = Path(res.best_checkpoint_path)
    # Check either relative or absolute
    assert (ctx.run_dir.parent.parent / best_ckpt).exists() or best_ckpt.exists() or (ctx.models_dir / f"lstm_single_trial_{res.best_trial_id}.pt").exists()
