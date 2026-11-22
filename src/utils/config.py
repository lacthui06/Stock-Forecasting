"""Configuration schemas and loaders for StockVision.

Strictly validates configurations against invariants defined in DEFINE.md and DESIGN.md.
"""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import yaml

from src.utils.errors import ConfigError


@dataclass(frozen=True)
class DataConfig:
    ticker: str = "NVDA"
    period: str = "5y"
    interval: str = "1d"
    target_col: str = "Close"
    cache_dir: str = "data/raw"
    lookback: int = 60
    horizon: int = 5
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    auto_adjust: bool = False
    start_date: Optional[str] = None
    end_date: Optional[str] = None


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.001
    early_stopping_patience: int = 10
    random_seed: int = 42
    device: str = "auto"
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class LSTMConfig:
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.2


@dataclass(frozen=True)
class CNNConfig:
    filters: List[int] = field(default_factory=lambda: [64, 32])
    kernel_size: int = 3
    dropout: float = 0.2


@dataclass(frozen=True)
class ARIMAConfig:
    order: List[int] = field(default_factory=lambda: [5, 1, 0])


@dataclass(frozen=True)
class ModelConfig:
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    arima: ARIMAConfig = field(default_factory=ARIMAConfig)


@dataclass(frozen=True)
class OutputConfig:
    runs_dir: str = "outputs/runs"
    published_dir: str = "outputs/published"


@dataclass(frozen=True)
class RollingEDAConfig:
    snapshot_id: str
    folds: Dict[str, tuple[date, date]]


@dataclass(frozen=True)
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)
    rolling_eda: Optional[RollingEDAConfig] = None


def validate_config(cfg: AppConfig) -> None:
    """Validate that the given configuration complies with all system invariants."""
    d = cfg.data
    # 1. Ratios must be positive and sum to 1.0
    if d.train_ratio <= 0 or d.val_ratio <= 0 or d.test_ratio <= 0:
        raise ConfigError("Split ratios (train, val, test) must all be strictly positive.")
    total_ratio = round(d.train_ratio + d.val_ratio + d.test_ratio, 6)
    if total_ratio != 1.0:
        raise ConfigError(f"Split ratios must sum to 1.0, got {total_ratio}")

    # 2. Window and horizon
    if d.lookback <= 0:
        raise ConfigError(f"lookback must be > 0, got {d.lookback}")
    if d.horizon <= 0:
        raise ConfigError(f"horizon must be > 0, got {d.horizon}")
    if d.lookback < d.horizon:
        raise ConfigError(f"lookback ({d.lookback}) should be >= horizon ({d.horizon})")

    # 3. Ticker and Target
    if not d.ticker or not isinstance(d.ticker, str):
        raise ConfigError("ticker must be a non-empty string.")
    if not d.target_col or not isinstance(d.target_col, str):
        raise ConfigError("target_col must be a non-empty string.")

    # 4. Training params
    t = cfg.training
    if t.epochs <= 0:
        raise ConfigError(f"epochs must be > 0, got {t.epochs}")
    if t.batch_size <= 0:
        raise ConfigError(f"batch_size must be > 0, got {t.batch_size}")
    if t.learning_rate <= 0:
        raise ConfigError(f"learning_rate must be > 0, got {t.learning_rate}")
    if t.early_stopping_patience <= 0:
        raise ConfigError(f"early_stopping_patience must be > 0, got {t.early_stopping_patience}")

    # 5. ARIMA order
    if len(cfg.models.arima.order) != 3:
        raise ConfigError(f"ARIMA order must have 3 integers (p, d, q), got {cfg.models.arima.order}")


def _dict_to_config(raw: Dict[str, Any]) -> AppConfig:
    data_dict = raw.get("data", {})
    train_dict = raw.get("training", {})
    models_dict = raw.get("models", {})
    out_dict = raw.get("outputs", {})

    lstm_dict = models_dict.get("lstm", {})
    cnn_dict = models_dict.get("cnn", {})
    arima_dict = models_dict.get("arima", {})

    data_cfg = DataConfig(**{k: v for k, v in data_dict.items() if hasattr(DataConfig, k)})
    train_cfg = TrainingConfig(**{k: v for k, v in train_dict.items() if hasattr(TrainingConfig, k)})
    lstm_cfg = LSTMConfig(**{k: v for k, v in lstm_dict.items() if hasattr(LSTMConfig, k)})
    cnn_cfg = CNNConfig(**{k: v for k, v in cnn_dict.items() if hasattr(CNNConfig, k)})
    arima_cfg = ARIMAConfig(**{k: v for k, v in arima_dict.items() if hasattr(ARIMAConfig, k)})
    models_cfg = ModelConfig(lstm=lstm_cfg, cnn=cnn_cfg, arima=arima_cfg)
    out_cfg = OutputConfig(**{k: v for k, v in out_dict.items() if hasattr(OutputConfig, k)})

    rolling = raw.get("rolling_eda")
    rolling_cfg = None
    if rolling is not None:
        try:
            snapshot_id = rolling["snapshot_id"]
            if not isinstance(snapshot_id, str) or not snapshot_id or Path(snapshot_id).name != snapshot_id or snapshot_id in (".", ".."):
                raise ValueError("snapshot_id must be a snapshot directory name")
            folds = {}
            for name, bounds in rolling["folds"].items():
                start, end = (date.fromisoformat(value) for value in bounds)
                if not isinstance(name, str) or not name.replace("-", "").isalnum() or start > end:
                    raise ValueError(f"invalid fold: {name}")
                folds[name] = (start, end)
            if not folds:
                raise ValueError("folds must not be empty")
            rolling_cfg = RollingEDAConfig(snapshot_id, folds)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid rolling_eda configuration: {exc}") from exc

    return AppConfig(data=data_cfg, training=train_cfg, models=models_cfg, outputs=out_cfg, rolling_eda=rolling_cfg)


def load_config(path: Union[str, Path]) -> AppConfig:
    """Load configuration from a YAML file, parse into dataclasses, and validate."""
    p = Path(path)
    if not p.exists():
        alt = Path(str(path).replace("configs/", "config/"))
        if alt.exists():
            p = alt
        else:
            raise ConfigError(f"Configuration file not found: {p}")
    try:
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except Exception as e:
        raise ConfigError(f"Failed to parse YAML file {p}: {e}") from e

    if not isinstance(raw, dict):
        raise ConfigError(f"Invalid YAML root structure in {p}, expected a mapping.")

    cfg = _dict_to_config(raw)
    validate_config(cfg)
    return cfg
