"""Global seed management and determinism configuration for StockVision."""

import os
import random
import numpy as np
import torch


def set_global_seed(seed: int = 42, deterministic: bool = True) -> int:
    """Set global random seeds for Python, NumPy, and PyTorch.

    Args:
        seed: The integer seed to set. Default is 42.
        deterministic: If True, configures PyTorch backends for deterministic operations
                       (with warn_only=True to prevent crashes on non-deterministic ops).

    Returns:
        The seed integer that was set.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    return seed
