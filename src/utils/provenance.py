"""Provenance and RunContext tracking for StockVision experiments.

Implements E12 traceability and immutable run storage mandated by DESIGN.md Section 4.6 & 5.7.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, Optional, Union

from src.utils.config import AppConfig
from src.utils.errors import ConfigError
from src.utils.io import ensure_dir, write_json, write_yaml


def get_git_commit() -> Optional[str]:
    """Retrieve current Git commit hash if in a git repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def capture_environment() -> Dict[str, Any]:
    """Capture full runtime, platform, hardware, and library versions."""
    packages = {}
    for lib in ["torch", "sklearn", "scipy", "statsmodels", "numpy", "pandas", "yfinance", "yaml", "matplotlib", "seaborn", "pytest", "optuna"]:
        try:
            mod = __import__(lib)
            packages[lib] = getattr(mod, "__version__", "installed")
        except ImportError:
            packages[lib] = "missing"

    gpu_info = {"cuda_available": False}
    try:
        import torch
        if torch.cuda.is_available():
            gpu_info = {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "device_count": torch.cuda.device_count(),
                "cuda_version": torch.version.cuda
            }
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "os_name": os.name,
        "gpu": gpu_info,
        "packages": packages,
        "git_commit": get_git_commit()
    }


class RunContext:
    """Manages an immutable experiment run folder and structured subdirectories."""

    def __init__(self, run_dir: Union[str, Path], run_id: str):
        self.run_dir = Path(run_dir)
        self.run_id = run_id

        # Subdirectories according to DESIGN.md §4.6
        self.eda_dir = self.run_dir / "eda"
        self.data_dir = self.run_dir / "data"
        self.preprocessing_dir = self.run_dir / "preprocessing"
        self.models_dir = self.run_dir / "models"
        self.tuning_dir = self.run_dir / "tuning"
        self.predictions_dir = self.run_dir / "predictions"
        self.metrics_dir = self.run_dir / "metrics"
        self.plots_dir = self.run_dir / "plots"
        self._extra: Dict[str, Any] = {}

    def record(self, key: str, value: Any) -> None:
        """Record arbitrary provenance metadata key-value."""
        self._extra[key] = value
        self.save_provenance()

    def init_layout(self) -> None:
        """Create all subdirectories if not yet present."""
        for d in [
            self.run_dir,
            self.eda_dir,
            self.data_dir,
            self.preprocessing_dir,
            self.models_dir,
            self.tuning_dir,
            self.predictions_dir,
            self.metrics_dir,
            self.plots_dir,
        ]:
            ensure_dir(d)

    def save_environment(self) -> Path:
        """Capture and write environment_snapshot.json."""
        env_data = capture_environment()
        out_path = self.run_dir / "environment_snapshot.json"
        return write_json(out_path, env_data)

    def save_provenance(self, meta: Optional[Dict[str, Any]] = None) -> Path:
        """Write provenance.json containing run metadata and source traces."""
        merged_extra = dict(self._extra)
        if meta:
            merged_extra.update(meta)
        prov = {
            "run_id": self.run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(),
            "extra": merged_extra,
        }
        out_path = self.run_dir / "provenance.json"
        return write_json(out_path, prov)

    def save_config(self, config: AppConfig) -> Path:
        """Write config.yaml in the run root for reproducibility."""
        from dataclasses import asdict
        out_path = self.run_dir / "config.yaml"
        return write_yaml(out_path, asdict(config))


def create_run(runs_base_dir: Union[str, Path], run_id: Optional[str] = None) -> RunContext:
    """Initialize a new experiment run with strict immutability checks."""
    base = Path(runs_base_dir)
    ensure_dir(base)

    if run_id is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{ts}"

    run_dir = base / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ConfigError(f"Run directory already exists and is non-empty: {run_dir}. Cannot overwrite.")

    ctx = RunContext(run_dir=run_dir, run_id=run_id)
    ctx.init_layout()
    ctx.save_environment()
    ctx.save_provenance()
    return ctx
