"""Runtime environment and hardware helpers for training and evaluation.

Adheres strictly to DESIGN.md Section 5.4.
"""

from contextlib import contextmanager
import platform
import time
from typing import Any, Dict, Generator, Optional
import torch

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def select_device(device_pref: str = "auto") -> torch.device:
    """Select compute device based on preference and hardware availability.
    
    Parameters
    ----------
    device_pref : str
        'auto', 'cuda', 'cpu', etc.
        
    Returns
    -------
    torch.device
    """
    pref = str(device_pref).strip().lower()
    if pref == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(pref)

    logger.info("Selected compute device: %s (preference='%s')", dev, device_pref)
    return dev


class Timer:
    """Accurate timing context manager recording wall-clock duration."""

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_sec: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.end_time = time.perf_counter()
        self.elapsed_sec = self.end_time - self.start_time


def get_hardware_info() -> Dict[str, Any]:
    """Capture runtime execution environment and hardware specs."""
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": platform.processor() or "unknown",
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["cuda_version"] = torch.version.cuda
    else:
        info["gpu_name"] = "None (CPU only)"

    return info
