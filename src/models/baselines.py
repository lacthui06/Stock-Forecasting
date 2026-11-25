"""Statistical Baseline Models: Linear Regression and ARIMA(5,1,0).

Adheres strictly to DESIGN.md Section 5.3 and walkthrough.md §2.3:
- LinearRegressionBaseline: Multi-output Scikit-Learn wrapper mapping (B, Lookback) -> (B, Horizon).
- ArimaBaseline: Statsmodels ARIMA(order=(5,1,0), trend="n") with apply(refit=False) rolling forecasting.
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults

from src.utils.errors import ConvergenceError, ModelNotFittedError, ShapeError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class LinearRegressionBaseline:
    """Multi-output Linear Regression baseline model.
    
    Supports both univariate (num_features=1) and multivariate inputs (F >= 1).
    
    Parameters
    ----------
    lookback : int
        Number of historical steps in input sequence (default: 60).
    horizon : int
        Number of forward steps to forecast (default: 5).
    num_features : int
        Number of features per time step (default: 1).
    """

    def __init__(self, lookback: int = 60, horizon: int = 5, num_features: int = 1) -> None:
        self.lookback = lookback
        self.horizon = horizon
        self.num_features = num_features
        self.model = LinearRegression(fit_intercept=True)
        self.is_fitted = False

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "LinearRegressionBaseline":
        """Fit Linear Regression model on training windows.
        
        Parameters
        ----------
        X : np.ndarray
            Input array of shape (N, lookback, F) or (N, lookback * F).
        Y : np.ndarray
            Target array of shape (N, horizon) or (N,).
        """
        X_arr = np.asarray(X)
        Y_arr = np.asarray(Y)

        X_flat = X_arr.reshape(X_arr.shape[0], -1)
        if X_flat.shape[1] % self.lookback != 0 or X_flat.shape[1] == 0:
            raise ShapeError(
                expected=f"(N, {self.lookback} * F)",
                actual=f"(N, {X_flat.shape[1]})",
                message=f"X feature dimension must be a positive multiple of lookback={self.lookback}, got {X_flat.shape[1]}",
            )
        self.num_features = X_flat.shape[1] // self.lookback
        expected_dim = self.lookback * self.num_features

        Y_2d = Y_arr.reshape(Y_arr.shape[0], -1)
        if Y_2d.shape[1] != self.horizon:
            raise ShapeError(
                expected=f"(N, {self.horizon})",
                actual=f"(N, {Y_2d.shape[1]})",
                message=f"Y target dimension must match horizon={self.horizon}, got {Y_2d.shape[1]}",
            )

        self.model.fit(X_flat, Y_2d)
        self.is_fitted = True
        logger.info(
            "Fitted LinearRegressionBaseline on %d samples (lookback=%d, features=%d -> horizon=%d)",
            len(X_flat),
            self.lookback,
            self.num_features,
            self.horizon,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict multi-step targets for input array.
        
        Parameters
        ----------
        X : np.ndarray
            Input array of shape (N, lookback, F) or (N, lookback * F).
            
        Returns
        -------
        np.ndarray
            Predictions of shape (N, horizon) with dtype float32.
        """
        if not self.is_fitted:
            raise ModelNotFittedError("LinearRegressionBaseline must be fitted before predict.")

        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        else:
            X_arr = X_arr.reshape(X_arr.shape[0], -1)

        expected_dim = self.lookback * self.num_features
        if X_arr.shape[1] != expected_dim:
            raise ShapeError(
                expected=f"(N, {expected_dim})",
                actual=f"(N, {X_arr.shape[1]})",
                message=f"Input window length must match lookback * num_features = {expected_dim}, got {X_arr.shape[1]}",
            )

        preds = self.model.predict(X_arr)
        return np.asarray(preds, dtype=np.float32)

    def count_parameters(self) -> int:
        """Return total number of model parameters (weights + intercepts)."""
        if not self.is_fitted:
            return (self.lookback * self.num_features + 1) * self.horizon
        return self.model.coef_.size + self.model.intercept_.size


class ArimaxBaseline:
    """ARIMAX(order=(5,1,0), trend='n') baseline model with exogenous features.
    
    Fitted strictly on the training series and exogenous variables. Uses statsmodels
    apply(refit=False) on evaluation windows to guarantee zero parameter re-estimation.
    
    Parameters
    ----------
    order : Tuple[int, int, int]
        ARIMA (p, d, q) order tuple (default: (5, 1, 0)).
    horizon : int
        Forecast horizon (default: 1).
    """

    def __init__(self, order: Tuple[int, int, int] = (5, 1, 0), horizon: int = 1) -> None:
        self.order = tuple(order)
        self.horizon = horizon
        self.results: Optional[ARIMAResults] = None
        self.is_fitted = False

    def fit(self, train_series: Union[np.ndarray, pd.Series], exog: Optional[np.ndarray] = None) -> "ArimaxBaseline":
        """Fit ARIMAX model on training series and exogenous variables."""
        series = np.asarray(train_series, dtype=np.float64).ravel()
        exog_arr = np.asarray(exog, dtype=np.float64) if exog is not None else None

        if len(series) < max(self.order[0] * 3, 30):
            raise ShapeError(
                expected=f"Train series length >= {max(self.order[0] * 3, 30)}",
                actual=f"length={len(series)}",
                message=f"Series too short to reliably fit ARIMAX{self.order}",
            )

        try:
            model = ARIMA(series, exog=exog_arr, order=self.order, trend="n")
            self.results = model.fit()
            self.is_fitted = True
            logger.info("Fitted ARIMAX%s on %d training steps with %s exog", str(self.order), len(series), str(exog_arr.shape if exog_arr is not None else None))
        except Exception as exc:
            raise ConvergenceError(f"ARIMAX{self.order} failed to converge on training series: {exc}") from exc

        return self

    def predict_range(self, endog_full: np.ndarray, exog_full: Optional[np.ndarray], start_idx: int, end_idx: int) -> np.ndarray:
        """Generate rolling forecasts on full series using frozen parameters."""
        if not self.is_fitted or self.results is None:
            raise ModelNotFittedError("ArimaxBaseline must be fitted before predict.")

        endog_arr = np.asarray(endog_full, dtype=np.float64).ravel()
        exog_arr = np.asarray(exog_full, dtype=np.float64) if exog_full is not None else None

        try:
            applied = self.results.apply(endog=endog_arr, exog=exog_arr, refit=False)
            preds = applied.predict(start=start_idx, end=end_idx, dynamic=False)
            return np.asarray(preds, dtype=np.float32)
        except Exception as exc:
            raise ConvergenceError(f"ARIMAX forecast failed on range [{start_idx}, {end_idx}]: {exc}") from exc

    def count_parameters(self) -> int:
        """Return total number of model parameters."""
        if not self.is_fitted or self.results is None:
            return sum(self.order)
        return len(self.results.params)


class ArimaBaseline:
    """ARIMA(order=(5,1,0), trend='n') baseline model.
    
    Fitted strictly on the training series. For new evaluation windows, uses
    statsmodels apply(refit=False) to maintain zero parameter re-estimation
    on test data while generating multi-step forecasts.
    
    Parameters
    ----------
    order : Tuple[int, int, int]
        ARIMA (p, d, q) order tuple (default: (5, 1, 0)).
    horizon : int
        Forecast horizon (default: 5).
    """

    def __init__(self, order: Tuple[int, int, int] = (5, 1, 0), horizon: int = 5) -> None:
        self.order = tuple(order)
        self.horizon = horizon
        self.results: Optional[ARIMAResults] = None
        self.is_fitted = False

    def fit(self, train_series: Union[np.ndarray, pd.Series]) -> "ArimaBaseline":
        """Fit ARIMA model on training series.
        
        Parameters
        ----------
        train_series : Union[np.ndarray, pd.Series]
            1D array or Series of historical prices from the Train split.
        """
        series = np.asarray(train_series, dtype=np.float64).ravel()
        if len(series) < max(self.order[0] * 3, 30):
            raise ShapeError(
                expected=f"Train series length >= {max(self.order[0] * 3, 30)}",
                actual=f"length={len(series)}",
                message=f"Series too short to reliably fit ARIMA{self.order}",
            )

        try:
            model = ARIMA(series, order=self.order, trend="n")
            self.results = model.fit()
            self.is_fitted = True
            logger.info("Fitted ARIMA%s on %d training steps", str(self.order), len(series))
        except Exception as exc:
            raise ConvergenceError(f"ARIMA{self.order} failed to converge on training series: {exc}") from exc

        return self

    def predict_window(self, window: np.ndarray, horizon: Optional[int] = None) -> np.ndarray:
        """Forecast multi-step horizon for a single lookback window.
        
        Uses apply(refit=False) to freeze estimated parameters and project forward.
        """
        if not self.is_fitted or self.results is None:
            raise ModelNotFittedError("ArimaBaseline must be fitted before predict.")

        h = horizon or self.horizon
        win_1d = np.asarray(window, dtype=np.float64).ravel()

        try:
            applied_res = self.results.apply(win_1d, refit=False)
            forecast_vals = applied_res.forecast(steps=h)
            return np.asarray(forecast_vals, dtype=np.float32)
        except Exception as exc:
            raise ConvergenceError(f"ARIMA forecast failed on window: {exc}") from exc

    def predict(self, X: np.ndarray, horizon: Optional[int] = None) -> np.ndarray:
        """Predict multi-step targets for a batch of input windows.
        
        Parameters
        ----------
        X : np.ndarray
            Input array of shape (N, lookback, 1) or (N, lookback) or 1D (lookback,).
            
        Returns
        -------
        np.ndarray
            Forecast array of shape (N, horizon) with dtype float32.
        """
        if not self.is_fitted or self.results is None:
            raise ModelNotFittedError("ArimaBaseline must be fitted before predict.")

        h = horizon or self.horizon
        X_arr = np.asarray(X, dtype=np.float64)

        if X_arr.ndim == 1:
            fc = self.predict_window(X_arr, horizon=h)
            return fc.reshape(1, -1)

        N = X_arr.shape[0]
        preds = np.zeros((N, h), dtype=np.float32)
        for i in range(N):
            win = X_arr[i].ravel()
            preds[i] = self.predict_window(win, horizon=h)

        return preds

    def predict_rolling(
        self,
        full_series: Union[np.ndarray, pd.Series],
        fit_end_idx: int,
        eval_start_idx: int,
        eval_end_idx: int,
        horizon: Optional[int] = None,
    ) -> np.ndarray:
        """Causal parameter-frozen sequential forecast using append(refit=False).

        Advances the fitted ARIMA state sequentially from `fit_end_idx` through
        `eval_end_idx - horizon` so that every prediction at origin `t` uses only
        observations at or before `t` with zero Kalman short-window truncation.
        """
        if not self.is_fitted or self.results is None:
            raise ModelNotFittedError("ArimaBaseline must be fitted before predict_rolling.")

        series = np.asarray(full_series, dtype=np.float64).ravel()
        h = horizon or self.horizon
        if eval_end_idx - eval_start_idx < h:
            raise ShapeError(
                expected=f"eval length >= horizon ({h})",
                actual=f"eval length={eval_end_idx - eval_start_idx}",
                message="Insufficient evaluation points for sequential ARIMA forecast.",
            )

        res = self.results
        if eval_start_idx > fit_end_idx:
            res = res.append(series[fit_end_idx:eval_start_idx], refit=False)

        n_windows = eval_end_idx - eval_start_idx - h + 1
        preds = np.zeros((n_windows, h), dtype=np.float32)
        for i in range(n_windows):
            preds[i] = np.asarray(res.forecast(steps=h), dtype=np.float32)
            if i + 1 < n_windows:
                res = res.append([series[eval_start_idx + i]], refit=False)
        return preds

    def count_parameters(self) -> int:
        """Return number of estimated AR/MA parameters."""
        return sum(self.order)
