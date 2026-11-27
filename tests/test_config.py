import pytest
from pathlib import Path

from src.utils.config import AppConfig, DataConfig, load_config, validate_config
from src.utils.errors import ConfigError


def test_default_config_loading():
    cfg_path = Path("config/default_config.yaml")
    assert cfg_path.exists()
    cfg = load_config(cfg_path)
    assert isinstance(cfg, AppConfig)
    assert cfg.data.ticker == "CTR.VN"
    assert cfg.data.lookback == 5
    assert cfg.data.horizon == 5
    assert cfg.training.batch_size == 32
    assert cfg.training.epochs == 20
    assert cfg.models.lstm.hidden_dim == 32
    assert cfg.models.arima.order == [5, 1, 0]


def test_invalid_split_ratio_raises_config_error():
    invalid_data = DataConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.1) # sum = 1.1
    cfg = AppConfig(data=invalid_data)
    with pytest.raises(ConfigError, match="Split ratios must sum to 1.0"):
        validate_config(cfg)


def test_invalid_negative_ratio_raises_config_error():
    invalid_data = DataConfig(train_ratio=-0.1, val_ratio=0.6, test_ratio=0.5)
    cfg = AppConfig(data=invalid_data)
    with pytest.raises(ConfigError, match="strictly positive"):
        validate_config(cfg)


def test_invalid_lookback_raises_config_error():
    invalid_data = DataConfig(lookback=0)
    cfg = AppConfig(data=invalid_data)
    with pytest.raises(ConfigError, match="lookback must be > 0"):
        validate_config(cfg)


def test_missing_config_file_raises_error():
    with pytest.raises(ConfigError, match="Configuration file not found"):
        load_config("config/non_existent_file.yaml")
