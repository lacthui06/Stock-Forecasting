"""Atomic PyTorch checkpoint persistence and loading.

Adheres strictly to DESIGN.md Section 5.4 and Section 6 (Acceptance Criteria E04).
"""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional, Union
import torch
import torch.nn as nn

from src.utils.errors import ArtifactMissingError
from src.utils.io import ensure_dir, relpath_str
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def compute_checkpoint_sha256(path: Union[str, Path]) -> str:
    """Compute SHA256 hash of a saved checkpoint file."""
    p = Path(path)
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    val_loss: float = 0.0,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save model and optimizer state atomically to prevent partial writes.
    
    Parameters
    ----------
    path : Union[str, Path]
        Destination file path (.pt).
    model : nn.Module
        PyTorch model instance.
    optimizer : Optional[torch.optim.Optimizer]
        PyTorch optimizer instance (optional).
    epoch : int
        Current training epoch.
    val_loss : float
        Validation loss associated with this checkpoint.
    extra : Optional[Dict[str, Any]]
        Arbitrary additional metadata (e.g. hyperparameters, metric values).
        
    Returns
    -------
    Path
        Path to the saved checkpoint file.
    """
    dest = Path(path).resolve()
    ensure_dir(dest.parent)

    state: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "torch_version": torch.__version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "extra": extra or {},
    }

    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()

    # Write atomically via temp file in same directory
    temp_file = tempfile.NamedTemporaryFile(
        dir=dest.parent,
        prefix=f".tmp_{dest.stem}_",
        suffix=".pt",
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()

    try:
        torch.save(state, temp_path)
        temp_path.replace(dest)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise exc

    logger.info("Saved atomic checkpoint to %s (epoch=%d, val_loss=%.6f)", relpath_str(dest), epoch, val_loss)
    return dest


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load model state from checkpoint into existing model instance.
    
    Parameters
    ----------
    path : Union[str, Path]
        Path to the saved checkpoint file.
    model : nn.Module
        Target model instance to load parameters into.
    optimizer : Optional[torch.optim.Optimizer]
        Optional optimizer instance to restore state into.
    device : Optional[torch.device]
        Target device for tensors.
        
    Returns
    -------
    Dict[str, Any]
        Metadata dictionary with keys ('epoch', 'val_loss', 'extra', 'sha256').
    """
    p = Path(path)
    if not p.exists():
        raise ArtifactMissingError(
            f"Checkpoint file not found at '{relpath_str(p)}'. Model weights cannot be restored."
        )

    map_loc = device if device is not None else torch.device("cpu")
    checkpoint = torch.load(p, map_location=map_loc, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    sha = compute_checkpoint_sha256(p)
    logger.info("Loaded checkpoint from %s (epoch=%d, val_loss=%.6f, sha256=%s...)",
                relpath_str(p), checkpoint.get("epoch", 0), checkpoint.get("val_loss", 0.0), sha[:10])

    return {
        "epoch": checkpoint.get("epoch", 0),
        "val_loss": checkpoint.get("val_loss", 0.0),
        "extra": checkpoint.get("extra", {}),
        "sha256": sha,
    }
