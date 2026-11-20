"""PyTorch Training loop with AdamW, Cosine Annealing, Early Stopping, and Checkpointing.

Adheres strictly to DESIGN.md Section 5.4, Section 6 (Acceptance Criteria E04),
and .agents/skills/time-series-dl-pipeline/SKILL.md.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.checkpoint import save_checkpoint
from src.training.runtime import Timer, select_device
from src.utils.config import TrainingConfig
from src.utils.errors import NonFiniteLossError
from src.utils.io import ensure_dir, relpath_str
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class FitResult:
    """Encapsulates results from model training."""
    best_epoch: int
    best_val_loss: float
    train_loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[float] = field(default_factory=list)
    learning_rate_history: List[float] = field(default_factory=list)
    train_time_sec: float = 0.0
    best_checkpoint_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "train_loss_history": self.train_loss_history,
            "val_loss_history": self.val_loss_history,
            "learning_rate_history": self.learning_rate_history,
            "train_time_sec": self.train_time_sec,
            "best_checkpoint_path": self.best_checkpoint_path,
        }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainingConfig,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    checkpoint_filename: str = "best_model.pt",
    trial: Optional[Any] = None,
    device: Optional[torch.device] = None,
    *,
    huber_delta: Optional[Union[float, List[float]]] = None,
    validation_metric: Optional[Callable] = None,
) -> FitResult:
    """Train a forecasting model with AdamW, Cosine Annealing, and Early Stopping.
    
    Parameters
    ----------
    model : nn.Module
        PyTorch model to train.
    train_loader : DataLoader
        DataLoader yielding (X, Y) batches for training.
    val_loader : DataLoader
        DataLoader yielding (X, Y) batches for validation.
    cfg : TrainingConfig
        Training hyperparameters (epochs, learning_rate, weight_decay, max_grad_norm, etc.).
    checkpoint_dir : Optional[Union[str, Path]]
        Directory to persist best checkpoint based on validation loss.
    checkpoint_filename : str
        Filename for the saved best checkpoint.
    trial : Optional[Any]
        Optional Optuna Trial instance for pruning and progress reporting.
    device : Optional[torch.device]
        Compute device. If None, selected automatically.
        
    Returns
    -------
    FitResult
        Structured training summary containing loss curves and best metrics.
    """
    dev = device if device is not None else select_device(cfg.device)
    model.to(dev)

    if isinstance(huber_delta, list):
        delta = torch.tensor(huber_delta, device=dev)

        def criterion(predicted, actual):
            error = (predicted - actual).abs()
            quadratic = torch.minimum(error, delta)
            return (0.5 * quadratic.square() + delta * (error - quadratic)).mean()
    else:
        criterion = nn.MSELoss() if huber_delta is None else nn.HuberLoss(delta=huber_delta)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.epochs,
        eta_min=0.0,
    )

    train_losses: List[float] = []
    val_losses: List[float] = []
    lrs: List[float] = []

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_checkpoint_path: Optional[str] = None

    if checkpoint_dir is not None:
        ckpt_dir_p = Path(checkpoint_dir).resolve()
        ensure_dir(ckpt_dir_p)
    else:
        ckpt_dir_p = None

    timer = Timer()
    with timer:
        for epoch in range(1, cfg.epochs + 1):
            # 1. Training Phase
            model.train()
            batch_losses: List[float] = []

            for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
                batch_x = batch_x.to(dev)
                batch_y = batch_y.to(dev)

                optimizer.zero_grad()
                preds = model(batch_x)
                loss = criterion(preds, batch_y)

                if torch.isnan(loss) or torch.isinf(loss):
                    raise NonFiniteLossError(
                        f"Non-finite loss ({loss.item()}) encountered at epoch {epoch}, batch {batch_idx}"
                    )

                loss.backward()

                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.max_grad_norm)

                optimizer.step()
                batch_losses.append(loss.item())

            epoch_train_loss = float(np.mean(batch_losses))
            train_losses.append(epoch_train_loss)

            # 2. Validation Phase
            model.eval()
            val_batch_losses: List[float] = []
            val_samples = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(dev)
                    batch_y = batch_y.to(dev)

                    preds = model(batch_x)
                    loss = (
                        criterion(preds, batch_y) if validation_metric is None
                        else validation_metric(batch_x, preds, batch_y)
                    )

                    if torch.isnan(loss) or torch.isinf(loss):
                        raise NonFiniteLossError(
                            f"Non-finite validation loss ({loss.item()}) at epoch {epoch}"
                        )

                    val_batch_losses.append(loss.item() * len(batch_x))
                    val_samples += len(batch_x)

            epoch_val_loss = float(sum(val_batch_losses) / max(1, val_samples))
            val_losses.append(epoch_val_loss)

            current_lr = optimizer.param_groups[0]["lr"]
            lrs.append(current_lr)
            scheduler.step()

            logger.info(
                "Epoch [%d/%d] - Train Loss: %.6f | Val Loss: %.6f | LR: %.6e",
                epoch,
                cfg.epochs,
                epoch_train_loss,
                epoch_val_loss,
                current_lr,
            )

            # 3. Optuna Pruning Hook
            if trial is not None:
                trial.report(epoch_val_loss, step=epoch)
                if trial.should_prune():
                    logger.info("Optuna trial pruned at epoch %d (Val Loss: %.6f)", epoch, epoch_val_loss)
                    from optuna.exceptions import TrialPruned
                    raise TrialPruned()

            # 4. Early Stopping and Best Checkpoint Tracking
            if epoch_val_loss < (best_val_loss - 1e-6):
                best_val_loss = epoch_val_loss
                best_epoch = epoch
                patience_counter = 0

                if ckpt_dir_p is not None:
                    target_ckpt = ckpt_dir_p / checkpoint_filename
                    save_checkpoint(
                        path=target_ckpt,
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        val_loss=epoch_val_loss,
                        extra={"best_epoch": best_epoch, "lr": current_lr},
                    )
                    best_checkpoint_path = relpath_str(target_ckpt)
            else:
                patience_counter += 1
                if patience_counter >= cfg.early_stopping_patience:
                    logger.info(
                        "Early stopping triggered at epoch %d (no validation improvement for %d epochs). Best Val Loss: %.6f at epoch %d",
                        epoch,
                        cfg.early_stopping_patience,
                        best_val_loss,
                        best_epoch,
                    )
                    break

    logger.info(
        "Finished training in %.2fs. Best Epoch: %d with Val Loss: %.6f",
        timer.elapsed_sec,
        best_epoch,
        best_val_loss,
    )

    return FitResult(
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        train_loss_history=train_losses,
        val_loss_history=val_losses,
        learning_rate_history=lrs,
        train_time_sec=timer.elapsed_sec,
        best_checkpoint_path=best_checkpoint_path,
    )


def sanity_overfit(
    model: nn.Module,
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    epochs: int = 100,
    lr: float = 0.01,
    target_loss: float = 0.01,
    device: Optional[torch.device] = None,
) -> float:
    """Sanity check: overfit a single small batch to near-zero loss.
    
    Verifies model architecture, tensor shapes, gradient backpropagation,
    and loss optimization sanity (DESIGN.md Section 6, Acceptance Criteria E04).
    
    Parameters
    ----------
    model : nn.Module
        PyTorch model to test.
    batch_x : torch.Tensor
        Single batch features tensor (Batch, Lookback, Channels).
    batch_y : torch.Tensor
        Single batch targets tensor (Batch, Horizon).
    epochs : int
        Maximum number of iterations.
    lr : float
        Learning rate for quick fitting.
    target_loss : float
        Loss threshold considered successful overfit (< 0.01).
        
    Returns
    -------
    float
        Final loss value achieved.
    """
    dev = device if device is not None else select_device("cpu")
    model.to(dev)
    model.train()

    bx = batch_x.to(dev)
    by = batch_y.to(dev)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    final_loss = float("inf")
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(bx)
        loss = criterion(preds, by)

        if torch.isnan(loss) or torch.isinf(loss):
            raise NonFiniteLossError(f"Sanity overfit encountered non-finite loss: {loss.item()}")

        loss.backward()
        optimizer.step()
        final_loss = loss.item()

        if final_loss < target_loss:
            break

    return final_loss
