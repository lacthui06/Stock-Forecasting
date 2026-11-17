import pytest
from pathlib import Path
import tempfile

from src.utils.provenance import capture_environment, create_run
from src.utils.io import write_json, read_json, sha256_text, sha256_file
from src.utils.errors import ConfigError


def test_capture_environment():
    env = capture_environment()
    assert "timestamp_utc" in env
    assert "python_version" in env
    assert "platform" in env
    assert "packages" in env
    assert env["packages"]["torch"] != "missing"
    assert env["packages"]["yfinance"] != "missing"
    assert env["packages"]["statsmodels"] != "missing"
    assert env["packages"]["optuna"] != "missing"


def test_create_run_and_subdirectories():
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = create_run(runs_base_dir=tmpdir, run_id="test_run_01")
        assert ctx.run_dir.exists()
        assert ctx.eda_dir.exists()
        assert ctx.data_dir.exists()
        assert ctx.preprocessing_dir.exists()
        assert ctx.models_dir.exists()
        assert ctx.tuning_dir.exists()
        assert ctx.predictions_dir.exists()
        assert ctx.metrics_dir.exists()
        assert ctx.plots_dir.exists()

        # Check that environment snapshot and provenance were created
        assert (ctx.run_dir / "environment_snapshot.json").exists()
        assert (ctx.run_dir / "provenance.json").exists()

        # Check immutability: attempting to re-create existing non-empty run must raise ConfigError
        with pytest.raises(ConfigError, match="Cannot overwrite"):
            create_run(runs_base_dir=tmpdir, run_id="test_run_01")


def test_io_and_sha256():
    with tempfile.TemporaryDirectory() as tmpdir:
        sample_file = Path(tmpdir) / "sample.json"
        data = {"hello": "world", "num": 42}
        write_json(sample_file, data)

        loaded = read_json(sample_file)
        assert loaded == data

        digest = sha256_file(sample_file)
        assert len(digest) == 64
        assert digest == sha256_text(sample_file.read_text(encoding="utf-8"))
