import pytest
from src.utils.errors import (
    StockVisionError,
    ConfigError,
    DataSourceError,
    SchemaMismatchError,
    DataQualityError,
    LeakageError,
    DataLeakageError,
    ShapeError,
    ArtifactMissingError,
    ModelNotFittedError,
    ConvergenceError,
)


def test_exception_inheritance():
    exceptions = [
        ConfigError("cfg"),
        DataSourceError("ds"),
        SchemaMismatchError("schema"),
        DataQualityError("quality"),
        LeakageError("leak"),
        DataLeakageError("data_leak"),
        ShapeError(expected=(32, 60, 1), actual=(32, 1, 60)),
        ArtifactMissingError("missing"),
        ModelNotFittedError("not_fitted"),
        ConvergenceError("convergence"),
    ]
    for exc in exceptions:
        assert isinstance(exc, StockVisionError)
        assert isinstance(exc, Exception)


def test_shape_error_attributes():
    err = ShapeError(expected=(10, 5), actual=(10, 1))
    assert err.expected == (10, 5)
    assert err.actual == (10, 1)
    assert "expected (10, 5), got (10, 1)" in str(err)
