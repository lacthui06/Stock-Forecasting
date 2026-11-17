"""Atomic IO and checksum utilities for StockVision."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Union
import yaml

from src.utils.errors import ArtifactMissingError


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def relpath_str(path: Union[str, Path]) -> str:
    """Format path as clean relative posix path to prevent leaking local OS user paths."""
    try:
        path_obj = Path(path).resolve()
        cwd = Path.cwd().resolve()
        rel = path_obj.relative_to(cwd)
        return rel.as_posix()
    except Exception:
        s = str(path).replace("\\", "/")
        import re
        s = re.sub(r"^[A-Za-z]:/[^/]+/[^/]+/Documents/Stock-Forecasting/?", "", s)
        return s


def atomic_write(path: Union[str, Path], content: Union[str, bytes], mode: str = "w", encoding: str = "utf-8") -> Path:
    """Write file atomically using a temporary file to avoid partial writes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.parent / f".tmp_{os.getpid()}_{p.name}"

    try:
        if "b" in mode:
            with open(tmp_path, "wb") as f:
                f.write(content if isinstance(content, bytes) else content.encode(encoding))
        else:
            with open(tmp_path, "w", encoding=encoding, newline="\n") as f:
                f.write(content if isinstance(content, str) else content.decode(encoding))

        # Atomic replace
        os.replace(tmp_path, p)
        return p
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def sha256_file(path: Union[str, Path]) -> str:
    """Compute SHA256 checksum of a file on disk."""
    p = Path(path)
    if not p.exists():
        raise ArtifactMissingError(f"Cannot compute hash, file not found: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_text(text: str) -> str:
    """Compute SHA256 checksum of a UTF-8 text string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Union[str, Path], data: Any, indent: int = 2) -> Path:
    """Write data to a JSON file atomically."""
    content = json.dumps(data, indent=indent, default=str, ensure_ascii=False)
    return atomic_write(path, content, mode="w", encoding="utf-8")


def read_json(path: Union[str, Path]) -> Any:
    """Read data from a JSON file."""
    p = Path(path)
    if not p.exists():
        raise ArtifactMissingError(f"JSON artifact not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def write_yaml(path: Union[str, Path], data: Any) -> Path:
    """Write data to a YAML file atomically."""
    content = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return atomic_write(path, content, mode="w", encoding="utf-8")


def read_yaml(path: Union[str, Path]) -> Any:
    """Read data from a YAML file."""
    p = Path(path)
    if not p.exists():
        raise ArtifactMissingError(f"YAML artifact not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
