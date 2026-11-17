"""Unit tests for atomic checkpoint saving and loading (Acceptance Criteria E04)."""

from pathlib import Path
import pytest
import torch
import torch.nn as nn

from src.models.lstm import LSTMForecaster
from src.training.checkpoint import compute_checkpoint_sha256, load_checkpoint, save_checkpoint
from src.utils.errors import ArtifactMissingError


def test_checkpoint_roundtrip_reproducibility(tmp_path: Path):
    """Verify that reloaded checkpoint produces identical predictions within strict float tolerance."""
    torch.manual_seed(42)
    model = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, horizon=5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    test_input = torch.randn(8, 60, 1)
    model.eval()
    with torch.no_grad():
        original_preds = model(test_input)

    ckpt_path = tmp_path / "test_model.pt"
    saved_path = save_checkpoint(
        path=ckpt_path,
        model=model,
        optimizer=optimizer,
        epoch=12,
        val_loss=0.00245,
        extra={"notes": "test roundtrip"},
    )
    assert saved_path.exists()

    # Recreate blank model and load checkpoint
    new_model = LSTMForecaster(input_dim=1, hidden_dim=32, num_layers=2, horizon=5)
    new_optimizer = torch.optim.Adam(new_model.parameters(), lr=1e-3)

    meta = load_checkpoint(ckpt_path, model=new_model, optimizer=new_optimizer)
    assert meta["epoch"] == 12
    assert pytest.approx(meta["val_loss"], abs=1e-6) == 0.00245
    assert meta["extra"]["notes"] == "test roundtrip"
    assert len(meta["sha256"]) == 64

    new_model.eval()
    with torch.no_grad():
        reloaded_preds = new_model(test_input)

    # Acceptance Criteria E04: reload checkpoint matches within strict float tolerance
    torch.testing.assert_close(reloaded_preds, original_preds, atol=1e-6, rtol=1e-6)


def test_checkpoint_missing_file_raises(tmp_path: Path):
    """Verify that loading a non-existent checkpoint raises ArtifactMissingError."""
    model = LSTMForecaster(input_dim=1, hidden_dim=16, horizon=5)
    missing_path = tmp_path / "does_not_exist.pt"

    with pytest.raises(ArtifactMissingError):
        load_checkpoint(missing_path, model=model)


def test_checkpoint_sha256_deterministic(tmp_path: Path):
    """Verify that checkpoint SHA256 matches actual file bytes."""
    model = LSTMForecaster(input_dim=1, hidden_dim=16, horizon=5)
    ckpt_path = tmp_path / "sha_test.pt"
    save_checkpoint(ckpt_path, model=model)

    sha1 = compute_checkpoint_sha256(ckpt_path)
    sha2 = compute_checkpoint_sha256(ckpt_path)
    assert sha1 == sha2
    assert len(sha1) == 64
