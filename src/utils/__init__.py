"""StockVision L0 Foundation Utilities package."""

from src.utils.errors import (
    StockVisionError,
    ConfigError,
    DataSourceError,
    SchemaMismatchError,
    DataQualityError,
    ReviewRequiredError,
    InsufficientSamplesError,
    LeakageError,
    DataLeakageError,
    NonFiniteLossError,
    ArtifactMissingError,
    ShapeError,
    ModelNotFittedError,
    ConvergenceError,
)
from src.utils.config import (
    AppConfig,
    DataConfig,
    TrainingConfig,
    ModelConfig,
    LSTMConfig,
    CNNConfig,
    ARIMAConfig,
    OutputConfig,
    load_config,
    validate_config,
)
from src.utils.seed import set_global_seed
from src.utils.io import (
    ensure_dir,
    atomic_write,
    sha256_file,
    sha256_text,
    write_json,
    read_json,
    write_yaml,
    read_yaml,
)
from src.utils.provenance import (
    RunContext,
    create_run,
    capture_environment,
    get_git_commit,
)
from src.utils.logging_utils import get_logger
from src.utils.plotting import apply_style, save_figure

__all__ = [
    # Errors
    "StockVisionError",
    "ConfigError",
    "DataSourceError",
    "SchemaMismatchError",
    "DataQualityError",
    "ReviewRequiredError",
    "InsufficientSamplesError",
    "LeakageError",
    "DataLeakageError",
    "NonFiniteLossError",
    "ArtifactMissingError",
    "ShapeError",
    "ModelNotFittedError",
    "ConvergenceError",
    # Config
    "AppConfig",
    "DataConfig",
    "TrainingConfig",
    "ModelConfig",
    "LSTMConfig",
    "CNNConfig",
    "ARIMAConfig",
    "OutputConfig",
    "load_config",
    "validate_config",
    # Seed
    "set_global_seed",
    # IO
    "ensure_dir",
    "atomic_write",
    "sha256_file",
    "sha256_text",
    "write_json",
    "read_json",
    "write_yaml",
    "read_yaml",
    # Provenance
    "RunContext",
    "create_run",
    "capture_environment",
    "get_git_commit",
    # Logging & Plots
    "get_logger",
    "apply_style",
    "save_figure",
]
