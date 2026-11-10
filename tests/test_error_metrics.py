# Description: Unit tests for its2s.metrics.error_metrics.compute_metrics, the
#   error metrics steps 1 and 2 score forecasts with: RMSE, MAE, MAPE (missing
#   with a warning when an actual is zero) and seasonal MASE.
# Usage: pytest tests/test_error_metrics.py
# Dependencies: pytest, numpy

import math
import warnings

import numpy as np
import pytest


class TestErrorMetrics:
    def test_perfect_predictions(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.arange(1.0, 101.0)
        m = compute_metrics(a, a)
        assert m.rmse == pytest.approx(0.0, abs=1e-10)
        assert m.mae == pytest.approx(0.0, abs=1e-10)

    def test_rmse_known_value(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.array([3.0, 3.0, 3.0])
        p = np.array([1.0, 2.0, 3.0])
        m = compute_metrics(a, p)
        expected_rmse = math.sqrt((4 + 1 + 0) / 3)
        assert m.rmse == pytest.approx(expected_rmse, rel=1e-6)

    def test_mae_known_value(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.array([3.0, 3.0, 3.0])
        p = np.array([1.0, 2.0, 3.0])
        m = compute_metrics(a, p)
        assert m.mae == pytest.approx(1.0, rel=1e-6)

    def test_mape_known_value(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.array([100.0, 200.0, 50.0])
        p = np.array([110.0, 190.0, 55.0])
        expected_mape = np.mean([10 / 100, 10 / 200, 5 / 50]) * 100
        m = compute_metrics(a, p)
        assert m.mape == pytest.approx(expected_mape, rel=1e-6)

    def test_mase_with_training_data(self):
        from its2s.metrics.error_metrics import compute_metrics
        training = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0,
                             24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0])
        a = np.array([40.0, 42.0])
        p = np.array([39.0, 44.0])
        m = compute_metrics(a, p, training_actual=training, seasonality=7)
        assert m.mase is not None
        assert isinstance(m.mase, float)
        # The arithmetic series steps by 2, so the lag-7 naive error is a
        # constant 14; model MAE is (1 + 2) / 2 = 1.5.
        assert m.mase_denominator == pytest.approx(14.0, rel=1e-10)
        assert m.mase == pytest.approx(1.5 / 14.0, rel=1e-10)
        assert m.mase_m == 7

    def test_mase_none_without_training(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.array([1.0, 2.0, 3.0])
        p = np.array([1.1, 2.1, 3.1])
        m = compute_metrics(a, p)
        assert m.mase is None
        assert m.mase_m is None
        assert m.mase_denominator is None

    def test_mase_requires_seasonality(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.array([1.0, 2.0])
        p = np.array([1.1, 2.1])
        training = np.arange(1.0, 30.0)
        with pytest.raises(ValueError, match="seasonality"):
            compute_metrics(a, p, training_actual=training)

    def test_mape_with_zeros_goes_nan_with_warning(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.array([0.0, 10.0, 20.0])
        p = np.array([5.0, 10.0, 25.0])
        with pytest.warns(UserWarning, match="1 of 3"):
            m = compute_metrics(a, p)
        assert np.isnan(m.mape)

    def test_mape_no_warning_without_zeros(self):
        from its2s.metrics.error_metrics import compute_metrics
        a = np.array([1.0, 10.0, 20.0])
        p = np.array([5.0, 10.0, 25.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = compute_metrics(a, p)
        assert np.isfinite(m.mape)

    def test_metrics_result_dataclass(self):
        from its2s.metrics.error_metrics import compute_metrics, MetricsResult
        a = np.array([1.0, 2.0, 3.0])
        p = np.array([1.1, 2.1, 3.1])
        m = compute_metrics(a, p)
        assert isinstance(m, MetricsResult)
        for attr in ("rmse", "mae", "mape", "mase", "mase_m",
                     "mase_denominator"):
            assert hasattr(m, attr)
        for gone in ("smape", "r2"):
            assert not hasattr(m, gone)
