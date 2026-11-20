"""Optuna Hyperparameter Tuning orchestration with BudgetGuard and StudyStore.

Adheres strictly to DESIGN.md Section 5.4, Section 6 (Acceptance Criteria E10),
and DEFINE.md hyperparameter search spaces:
- TPESampler(n_startup_trials=3, seed=42)
- MedianPruner(n_startup_trials=5, n_warmup_steps=10, interval_steps=1, n_min_trials=1)
- BudgetGuard: maximum 10 trials per study, max 40 trials total, max 2000 total epochs
- StudyStore: structured trial record persistence in <study>_trials.jsonl
- Dedicated checkpoint saved per trial with no replacement trials generated for pruned/failed runs.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
import optuna
from optuna.exceptions import TrialPruned
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import torch
from torch.utils.data import DataLoader

from src.datasets.windows import WindowDataset, WindowSet
from src.models.cnn import CNN1DForecaster
from src.models.lstm import LSTMForecaster
from src.training.runtime import Timer, select_device
from src.training.trainer import FitResult, fit
from src.utils.config import AppConfig, TrainingConfig
from src.utils.errors import BudgetExceededError, StockVisionError
from src.utils.io import ensure_dir, read_json, relpath_str, sha256_file, write_json
from src.utils.logging_utils import get_logger
from src.utils.provenance import RunContext

logger = get_logger(__name__)

# Suppress overly verbose Optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TrialRecord:
    """Encapsulates execution record of a single Optuna trial."""
    trial_id: int
    state: str  # "COMPLETE", "PRUNED", "FAIL"
    params: Dict[str, Any]
    objective_val_mse_scaled: Optional[float] = None
    best_epoch: int = 0
    epochs_run: int = 0
    duration_s: float = 0.0
    checkpoint_path: Optional[str] = None
    error_message: Optional[str] = None
    objective_val_mae_usd: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrialRecord":
        return cls(**data)


class BudgetGuard:
    """Enforces computational budget limits across studies.
    
    Guards against unbounded tuning runs:
    - Maximum 10 trials per study
    - Maximum 40 trials total
    - Maximum 2000 total trial-epochs
    """

    def __init__(
        self,
        max_trials_per_study: int = 10,
        max_total_trials: int = 40,
        max_total_epochs: int = 2000,
    ) -> None:
        self.max_trials_per_study = max_trials_per_study
        self.max_total_trials = max_total_trials
        self.max_total_epochs = max_total_epochs

        self.study_trial_counts: Dict[str, int] = {}
        self.total_epochs_run: int = 0

    def check_can_run_trial(self, study_name: str) -> None:
        """Verify that running one more trial does not violate budget."""
        current_study_trials = self.study_trial_counts.get(study_name, 0)
        if current_study_trials >= self.max_trials_per_study:
            raise BudgetExceededError(
                f"Study '{study_name}' has reached its trial budget limit ({current_study_trials}/{self.max_trials_per_study})"
            )

        total_trials = sum(self.study_trial_counts.values())
        if total_trials >= self.max_total_trials:
            raise BudgetExceededError(
                f"Total trial budget across all studies exceeded ({total_trials}/{self.max_total_trials})"
            )

        if self.total_epochs_run >= self.max_total_epochs:
            raise BudgetExceededError(
                f"Total epoch budget across all studies exceeded ({self.total_epochs_run}/{self.max_total_epochs})"
            )

    def record_trial_start(self, study_name: str) -> None:
        """Register commencement of a trial."""
        self.study_trial_counts[study_name] = self.study_trial_counts.get(study_name, 0) + 1

    def record_trial_epochs(self, epochs: int) -> None:
        """Register epochs consumed by a trial."""
        self.total_epochs_run += max(0, int(epochs))


class StudyStore:
    """Persists and manages trial records in a JSONL file."""

    def __init__(self, jsonl_path: Union[str, Path]) -> None:
        self.path = Path(jsonl_path).resolve()
        ensure_dir(self.path.parent)

    def append_record(self, record: TrialRecord) -> None:
        """Atomically append a trial record to the JSONL log."""
        line = json.dumps(record.to_dict()) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)

    def load_records(self) -> List[TrialRecord]:
        """Read all recorded trials from disk."""
        if not self.path.exists():
            return []
        records = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    records.append(TrialRecord.from_dict(json.loads(stripped)))
        return records

    def count_trials(self) -> int:
        """Count total trials persisted."""
        return len(self.load_records())

    def count_complete_trials(self) -> int:
        """Count COMPLETE trials persisted."""
        return sum(1 for r in self.load_records() if r.state == "COMPLETE")


@dataclass
class StudyResult:
    """Encapsulates outcome of an executed Optuna study."""
    study_name: str
    best_trial_id: int
    best_val_mse: Optional[float]
    best_params: Dict[str, Any]
    best_checkpoint_path: str
    trials: List[TrialRecord] = field(default_factory=list)
    best_val_mae_usd: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "study_name": self.study_name,
            "best_trial_id": self.best_trial_id,
            "best_val_mse": self.best_val_mse,
            **({"best_val_mae_usd": self.best_val_mae_usd} if self.best_val_mae_usd is not None else {}),
            "best_params": self.best_params,
            "best_checkpoint_path": self.best_checkpoint_path,
            "trial_count": len(self.trials),
            "complete_count": sum(1 for t in self.trials if t.state == "COMPLETE"),
            "pruned_count": sum(1 for t in self.trials if t.state == "PRUNED"),
            "fail_count": sum(1 for t in self.trials if t.state == "FAIL"),
        }


def run_study(
    name: str,
    train_ws: WindowSet,
    val_ws: WindowSet,
    cfg: AppConfig,
    ctx: RunContext,
    budget_guard: Optional[BudgetGuard] = None,
    store: Optional[StudyStore] = None,
    n_trials: int = 10,
    seed: int = 42,
    device: Optional[torch.device] = None,
    **fit_options,
) -> StudyResult:
    """Execute an Optuna hyperparameter optimization study for a model architecture.
    
    Parameters
    ----------
    name : str
        Study identifier: 'lstm_single', 'cnn_single', 'lstm_direct5', or 'cnn_direct5'.
    train_ws : WindowSet
        Training sliding window partition.
    val_ws : WindowSet
        Validation sliding window partition.
    cfg : AppConfig
        Global application configuration.
    ctx : RunContext
        RunContext holding models_dir, tuning_dir, etc.
    budget_guard : Optional[BudgetGuard]
        BudgetGuard instance tracking trials and epochs.
    store : Optional[StudyStore]
        StudyStore instance for trial record persistence.
    n_trials : int
        Maximum number of trials to run in this study (default: 10).
    seed : int
        Random seed for TPESampler (default: 42).
    device : Optional[torch.device]
        Target compute device.
        
    Returns
    -------
    StudyResult
        Summary of the study containing best parameters, val MSE, and checkpoint path.
    """
    uses_mae = fit_options.get("validation_metric") is not None
    objective_field = "objective_val_mae_usd" if uses_mae else "objective_val_mse_scaled"
    study_name = name.strip().lower()
    logger.info("Initializing Optuna study '%s' (budget=%d trials)...", study_name, n_trials)

    bg = budget_guard if budget_guard is not None else BudgetGuard(max_trials_per_study=n_trials)
    study_store = store if store is not None else StudyStore(ctx.tuning_dir / f"{study_name}_trials.jsonl")

    # Dataloaders
    train_loader = DataLoader(
        WindowDataset(train_ws),
        batch_size=cfg.training.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        WindowDataset(val_ws),
        batch_size=cfg.training.batch_size,
        shuffle=False,
    )

    # Sampler and Pruner according to DESIGN.md Section 5.4
    sampler = TPESampler(n_startup_trials=3, seed=seed)
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10, interval_steps=1, n_min_trials=1)

    optuna_study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )

    remaining_trials = n_trials - study_store.count_trials()
    if remaining_trials <= 0:
        logger.info("Study '%s' has already completed its budget (%d trials logged).", study_name, n_trials)
    else:
        logger.info("Study '%s' running %d trial(s)...", study_name, remaining_trials)

    def objective(trial: optuna.Trial) -> float:
        bg.check_can_run_trial(study_name)
        bg.record_trial_start(study_name)

        trial_start = time.perf_counter()
        trial_id = trial.number

        # 1. Hyperparameter Sampling
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

        if "bilstm" in study_name or "bi_lstm" in study_name:
            hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
            num_layers = trial.suggest_categorical("num_layers", [1, 2])
            dropout = trial.suggest_float("dropout", 0.0, 0.3, step=0.1)
            model = LSTMForecaster(
                input_dim=1,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                horizon=train_ws.horizon,
                bidirectional=True,
            )
            sampled_params = {
                "lr": lr,
                "weight_decay": weight_decay,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
                "bidirectional": True,
            }
        elif "lstm" in study_name:
            hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
            model = LSTMForecaster(
                input_dim=1,
                hidden_dim=hidden_dim,
                num_layers=2,
                dropout=0.2,
                horizon=train_ws.horizon,
                bidirectional=False,
            )
            sampled_params = {
                "lr": lr,
                "weight_decay": weight_decay,
                "hidden_dim": hidden_dim,
                "num_layers": 2,
                "dropout": 0.2,
                "bidirectional": False,
            }
        elif "cnn" in study_name:
            channels = trial.suggest_categorical("channels", [32, 64, 128])
            model = CNN1DForecaster(
                input_dim=1,
                channels=channels,
                kernel_size=3,
                dropout=0.2,
                horizon=train_ws.horizon,
            )
            sampled_params = {
                "lr": lr,
                "weight_decay": weight_decay,
                "channels": channels,
                "kernel_size": 3,
                "dropout": 0.2,
            }
        else:
            raise StockVisionError(f"Unsupported model family in study name '{study_name}'")

        # 2. Training Setup
        trial_train_cfg = TrainingConfig(
            batch_size=cfg.training.batch_size,
            epochs=cfg.training.epochs,
            learning_rate=lr,
            weight_decay=weight_decay,
            early_stopping_patience=cfg.training.early_stopping_patience,
            max_grad_norm=cfg.training.max_grad_norm,
            device=cfg.training.device,
        )

        ckpt_filename = f"{study_name}_trial_{trial_id}.pt"
        ckpt_dir = ctx.models_dir
        target_ckpt_path = ckpt_dir / ckpt_filename

        try:
            fit_result = fit(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                cfg=trial_train_cfg,
                checkpoint_dir=ckpt_dir,
                checkpoint_filename=ckpt_filename,
                trial=trial,
                device=device,
                **fit_options,
            )

            duration = time.perf_counter() - trial_start
            epochs_run = len(fit_result.val_loss_history)
            bg.record_trial_epochs(epochs_run)

            record = TrialRecord(
                trial_id=trial_id,
                state="COMPLETE",
                params=sampled_params,
                **{objective_field: float(fit_result.best_val_loss)},
                best_epoch=fit_result.best_epoch,
                epochs_run=epochs_run,
                duration_s=round(duration, 3),
                checkpoint_path=relpath_str(target_ckpt_path),
            )
            study_store.append_record(record)
            logger.info("Trial %d COMPLETE: validation objective = %.6f (best epoch %d/%d) in %.2fs",
                        trial_id, fit_result.best_val_loss, fit_result.best_epoch, epochs_run, duration)
            return float(fit_result.best_val_loss)

        except TrialPruned as prune_exc:
            duration = time.perf_counter() - trial_start
            record = TrialRecord(
                trial_id=trial_id,
                state="PRUNED",
                params=sampled_params,
                duration_s=round(duration, 3),
            )
            study_store.append_record(record)
            logger.info("Trial %d PRUNED by MedianPruner in %.2fs", trial_id, duration)
            raise prune_exc

        except Exception as exc:
            duration = time.perf_counter() - trial_start
            record = TrialRecord(
                trial_id=trial_id,
                state="FAIL",
                params=sampled_params,
                duration_s=round(duration, 3),
                error_message=str(exc),
            )
            study_store.append_record(record)
            logger.warning("Trial %d FAILED: %s", trial_id, exc)
            raise exc

    # Execute Optuna study
    if remaining_trials > 0:
        optuna_study.optimize(objective, n_trials=remaining_trials)

    # 3. Analyze all persisted records
    all_records = study_store.load_records()
    complete_records = [r for r in all_records if r.state == "COMPLETE" and getattr(r, objective_field) is not None]

    if not complete_records:
        raise StockVisionError(
            f"Study '{study_name}' finished without any COMPLETE trial. All {len(all_records)} trials either failed or were pruned."
        )

    best_record = min(complete_records, key=lambda r: getattr(r, objective_field))

    logger.info(
        "Study '%s' Selection: Best Trial #%d with validation objective = %.6f (Checkpoint: %s)",
        study_name,
        best_record.trial_id,
        getattr(best_record, objective_field),
        best_record.checkpoint_path,
    )

    return StudyResult(
        study_name=study_name,
        best_trial_id=best_record.trial_id,
        best_val_mse=best_record.objective_val_mse_scaled,  # type: ignore
        best_params=best_record.params,
        best_checkpoint_path=best_record.checkpoint_path or "",
        trials=all_records,
        best_val_mae_usd=best_record.objective_val_mae_usd,
    )


def lock_selection_manifest(
    studies: Dict[str, StudyResult],
    ctx: RunContext,
    baseline_refs: Optional[Dict[str, Any]] = None,
) -> Path:
    """Compile and permanently lock selection_manifest.json with integrity hashes.
    
    Adheres strictly to DESIGN.md Section 5.3 (Data contracts):
    - study, trial_id, objective, checkpoint_sha256
    - baseline_refs
    - locked_at timestamp
    - sets selection_locked = True
    
    Parameters
    ----------
    studies : Dict[str, StudyResult]
        Dictionary mapping study_name -> StudyResult.
    ctx : RunContext
        Active run context.
    baseline_refs : Optional[Dict[str, Any]]
        Optional reference metadata for baselines (Linear Regression, ARIMA).
        
    Returns
    -------
    Path
        Path to locked selection_manifest.json.
    """
    from datetime import datetime, timezone

    locked_studies = {}
    for s_name, res in studies.items():
        ckpt_path = Path(res.best_checkpoint_path)
        if not ckpt_path.is_absolute():
            ckpt_path = Path.cwd() / ckpt_path

        ckpt_hash = sha256_file(ckpt_path) if ckpt_path.exists() else ""
        locked_studies[s_name] = {
            "trial_id": res.best_trial_id,
            "objective_val_mse_scaled": res.best_val_mse,
            **({"objective_val_mae_usd": res.best_val_mae_usd} if res.best_val_mae_usd is not None else {}),
            "best_params": res.best_params,
            "checkpoint_path": relpath_str(ckpt_path),
            "checkpoint_sha256": ckpt_hash,
        }

    manifest_data = {
        "run_id": ctx.run_id,
        "selection_locked": True,
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "studies": locked_studies,
        "baseline_refs": baseline_refs or {},
    }

    manifest_path = ctx.models_dir / "selection_manifest.json"
    write_json(manifest_path, manifest_data)
    ctx.record("selection_locked", True)
    ctx.record("selection_manifest_path", relpath_str(manifest_path))

    logger.info("Successfully locked selection manifest -> %s (%d studies)", relpath_str(manifest_path), len(studies))
    return manifest_path
