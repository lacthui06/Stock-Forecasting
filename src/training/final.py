"""Fit a fresh model using the hyperparameters selected on validation."""

from dataclasses import replace

from torch.utils.data import DataLoader

from src.datasets.windows import WindowDataset, WindowSet
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.training.trainer import FitResult, fit
from src.training.tuning import StudyResult
from src.utils.config import TrainingConfig
from src.utils.errors import ConfigError
from src.utils.provenance import RunContext
from src.utils.seed import set_global_seed


def build_selected_model(study: StudyResult, horizon: int):
    params = study.best_params
    family = study.study_name.split("_", 1)[0]
    if family == "cnn":
        return CNN1DForecaster(
            input_dim=1, channels=params["channels"], kernel_size=params["kernel_size"],
            dropout=params["dropout"], horizon=horizon,
        )
    if family in ("lstm", "bilstm"):
        return LSTMForecaster(
            input_dim=1, hidden_dim=params["hidden_dim"], num_layers=params["num_layers"],
            dropout=params["dropout"], horizon=horizon, bidirectional=family == "bilstm",
        )
    raise ConfigError(f"Unknown model family: {family}")


def fit_selected(
    study: StudyResult,
    train: WindowSet,
    validation: WindowSet,
    config: TrainingConfig,
    ctx: RunContext,
    **fit_options,
) -> tuple[StudyResult, FitResult]:
    """Train all windows with the configured validation checkpoint criterion."""
    set_global_seed(config.random_seed)
    model = build_selected_model(study, train.horizon)
    train_loader = DataLoader(WindowDataset(train), batch_size=config.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(WindowDataset(validation), batch_size=config.batch_size, drop_last=False)
    fitted = fit(
        model, train_loader, val_loader,
        replace(config, learning_rate=study.best_params["lr"], weight_decay=study.best_params["weight_decay"]),
        checkpoint_dir=ctx.models_dir,
        checkpoint_filename=f"{study.study_name}_final.pt",
        **fit_options,
    )
    if not fitted.best_checkpoint_path:
        raise ConfigError(f"No final checkpoint was produced for {study.study_name}.")
    final = replace(study, best_checkpoint_path=fitted.best_checkpoint_path)
    return final, fitted
