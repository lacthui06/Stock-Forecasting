"""Unit tests for training loop, early stopping, and sanity overfit (Acceptance Criteria E04)."""

from pathlib import Path
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.training.trainer import FitResult, fit, sanity_overfit
from src.utils.config import TrainingConfig
from src.utils.errors import NonFiniteLossError


def test_sanity_overfit_lstm():
    """Verify LSTM can overfit 1 single batch to near-zero loss (< 0.01)."""
    torch.manual_seed(42)
    model = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=1, horizon=5)
    batch_x = torch.randn(4, 60, 1)
    batch_y = torch.randn(4, 5)

    final_loss = sanity_overfit(
        model,
        batch_x,
        batch_y,
        epochs=120,
        lr=0.02,
        target_loss=0.01,
    )
    assert final_loss < 0.01, f"Sanity overfit did not reach target loss: {final_loss}"


def test_sanity_overfit_cnn():
    """Verify CNN can overfit 1 single batch to near-zero loss (< 0.01) with regularization disabled."""
    torch.manual_seed(42)
    model = CNN1DForecaster(input_dim=1, channels=32, kernel_size=3, dropout=0.0, horizon=5)
    batch_x = torch.randn(4, 60, 1)
    batch_y = torch.randn(4, 5)

    final_loss = sanity_overfit(
        model,
        batch_x,
        batch_y,
        epochs=150,
        lr=0.01,
        target_loss=0.01,
    )
    assert final_loss < 0.01, f"Sanity overfit did not reach target loss: {final_loss}"


def test_fit_training_loop_with_early_stopping(tmp_path: Path):
    """Verify full training loop with early stopping, history tracking, and checkpoint saving."""
    torch.manual_seed(42)
    train_x = torch.randn(64, 60, 1)
    train_y = torch.randn(64, 5)
    val_x = torch.randn(32, 60, 1)
    val_y = torch.randn(32, 5)

    train_ds = TensorDataset(train_x, train_y)
    val_ds = TensorDataset(val_x, val_y)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    model = LSTMForecaster(input_dim=1, hidden_dim=16, num_layers=1, horizon=5)
    cfg = TrainingConfig(
        batch_size=16,
        epochs=15,
        learning_rate=0.01,
        early_stopping_patience=3,
        weight_decay=1e-4,
    )

    ckpt_dir = tmp_path / "checkpoints"
    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        checkpoint_dir=ckpt_dir,
        checkpoint_filename="best.pt",
    )

    assert isinstance(result, FitResult)
    assert result.best_epoch > 0
    assert result.best_val_loss > 0.0
    assert len(result.train_loss_history) > 0
    assert len(result.val_loss_history) == len(result.train_loss_history)
    assert result.train_time_sec > 0.0
    assert result.best_checkpoint_path is not None
    assert (ckpt_dir / "best.pt").exists()


def test_fit_non_finite_loss_raises():
    """Verify that NaN or Inf loss immediately raises NonFiniteLossError."""
    model = LSTMForecaster(input_dim=1, hidden_dim=16, horizon=5)
    # Inf input
    train_x = torch.full((16, 60, 1), float("nan"))
    train_y = torch.randn(16, 5)

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=8)
    val_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=8)

    cfg = TrainingConfig(epochs=2)
    with pytest.raises(NonFiniteLossError):
        fit(model, train_loader, val_loader, cfg)
