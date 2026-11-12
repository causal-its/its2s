# Description: Direct tests of the family classes, fit and forecast outside
#   the workflow: the shared model contract across all three families (arima,
#   prophet_xgb, neuralprophet), each family's own behaviour, and the shared
#   time-feature helper. The five calls on these families are tested in
#   test_workflow_scenarios.py.
# Usage: python -m pytest tests/test_models.py -v --tb=short
# Dependencies: pytest, numpy, pandas, its2s

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import (
    _NP_FAST_PARAMS,
    _has_neuralprophet,
    _run_quiet,
    collect_model_params,
    declared,
    make_daily_series,
    make_series_with_covariates,
    make_short_series,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore::FutureWarning"),
    pytest.mark.filterwarnings("ignore::UserWarning"),
]

# ---------------------------------------------------------------------------
# Module-level model parametrization
# ---------------------------------------------------------------------------
# _MODEL_PARAMS: list of (model_name, ModelClass, init_params).
# NeuralProphet is included only when its dependencies are installed.
_MODEL_PARAMS = collect_model_params()
_MODEL_IDS = [name for name, _, _ in _MODEL_PARAMS]


def _windows(df, intervention_date, test_days, post_event_days, date_col="ds"):
    """The rows a family is fit on and forecasts, cut by calendar days: the
    training window ends test_days before the event, and the forecast covers
    the test window and the first post_event_days days after the event."""
    event = pd.Timestamp(intervention_date)
    test_start = event - pd.Timedelta(days=test_days)
    end = event + pd.Timedelta(days=post_event_days)
    dates = df[date_col]
    return SimpleNamespace(
        train_df=df[dates < test_start].copy(),
        full_predict_df=df[(dates >= test_start) & (dates <= end)].copy())


# ===================================================================
# Model Contract (parametrized across all 4 models)
# ===================================================================
class TestModelContract:
    """Verify that every model satisfies the base interface contract."""

    @pytest.fixture(scope="class")
    def train_test_data(self):
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1001)
        return _windows(df, intv, 30, 30)

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_fit_returns_fit_result(self, name, cls, params, train_test_data):
        from its2s.models.base import FitResult
        model = cls(params=params)
        fr = _run_quiet(model.fit, train_test_data.train_df)
        assert isinstance(fr, FitResult)
        assert len(fr.fitted_values) == len(train_test_data.train_df)
        assert len(fr.residuals) == len(train_test_data.train_df)

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_predict_returns_prediction_result(self, name, cls, params, train_test_data):
        from its2s.models.base import PredictionResult
        model = cls(params=params)
        _run_quiet(model.fit, train_test_data.train_df)
        pr = _run_quiet(model.predict, train_test_data.full_predict_df)
        assert isinstance(pr, PredictionResult)
        assert len(pr.predicted) == len(train_test_data.full_predict_df)

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_clone_fresh_returns_unfitted(self, name, cls, params, train_test_data):
        model = cls(params=params)
        _run_quiet(model.fit, train_test_data.train_df)
        clone = model.clone_fresh()
        assert clone._fit_result is None
        assert clone is not model

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_clone_fresh_can_refit(self, name, cls, params, train_test_data):
        from its2s.models.base import FitResult
        model = cls(params=params)
        _run_quiet(model.fit, train_test_data.train_df)
        clone = model.clone_fresh()
        fr = _run_quiet(clone.fit, train_test_data.train_df)
        assert isinstance(fr, FitResult)

    def test_every_registered_family_is_in_the_contract(self):
        # A family added to the registry must also be added to
        # collect_model_params, or none of these contract tests would run on it.
        from its2s.models.families import FAMILIES
        missing = set(FAMILIES) - set(_MODEL_IDS)
        if not _has_neuralprophet():
            missing.discard("neuralprophet")
        assert not missing, f"families outside the contract tests: {sorted(missing)}"

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_forecast_moves_with_a_covariate(self, name, cls, params):
        if name == "neuralprophet":
            pytest.skip("neuralprophet reads covariates only at lags, and at the fast test "
                        "settings its response to a shifted covariate changes sign between "
                        "identical runs; it is withheld from the workflow, and this test "
                        "must pass before it returns")
        # A covariate the family is handed must reach the forecast. On a
        # series y = 50 + 5x + noise, raising every future x by 1 must raise
        # the forecast by at least half the true 5 on average. A family that
        # silently drops the covariate gives an unchanged forecast. Rows a
        # family cannot forecast (its start-up rows) are NaN and skipped.
        rng = np.random.default_rng(1107)
        n, beta = 300, 5.0
        x = rng.normal(0, 1, n)
        df = pd.DataFrame({"ds": pd.date_range("2021-01-01", periods=n, freq="D"),
                           "y": 50 + beta * x + rng.normal(0, 1, n), "x": x})
        train, future = df.iloc[:250], df.iloc[250:]
        model = cls(params=params)
        _run_quiet(model.fit, train, covariate_cols=["x"])
        base = _run_quiet(model.predict, future, covariate_cols=["x"]).predicted
        raised = _run_quiet(model.predict, future.assign(x=future["x"] + 1.0),
                            covariate_cols=["x"]).predicted
        shift = np.nanmean(np.asarray(raised, dtype=float) - np.asarray(base, dtype=float))
        assert shift > beta / 2, f"[{name}] forecast moved by {shift:.2f} for +1 in x"

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_residuals_near_zero_mean(self, name, cls, params, train_test_data):
        model = cls(params=params)
        fr = _run_quiet(model.fit, train_test_data.train_df)
        assert abs(np.nanmean(fr.residuals)) < 20.0

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_fitted_plus_residuals_eq_actual(self, name, cls, params, train_test_data):
        model = cls(params=params)
        fr = _run_quiet(model.fit, train_test_data.train_df)
        reconstructed = fr.fitted_values + fr.residuals
        actual = train_test_data.train_df["y"].values
        finite_mask = np.isfinite(reconstructed)
        assert finite_mask.sum() > 0
        np.testing.assert_allclose(
            reconstructed[finite_mask], actual[finite_mask], rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("name,cls,params", _MODEL_PARAMS, ids=_MODEL_IDS)
    def test_clone_fresh_does_not_share_nested_params(self, name, cls, params):
        """A clone's nested param dicts must be independent copies: MBB refits
        clone per draw, and a shared sub-dict would let a mutation on one clone
        silently propagate to the parent and all later draws."""
        nested = {**params, "prophet": {"changepoint_prior_scale": 0.05}}
        model = cls(params=nested)
        clone = model.clone_fresh()
        assert clone.params == model.params
        clone.params["prophet"]["changepoint_prior_scale"] = 0.99
        assert model.params["prophet"]["changepoint_prior_scale"] == 0.05



# ===================================================================
# ARIMA-Specific Unit Tests
# ===================================================================
class TestARIMASpecific:
    """Tests for ARIMA behaviors that are not shared with other models."""

    def test_fixed_order_preserved_in_clone(self):
        from its2s.models.arima import ARIMAModel
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1100)
        splits = _windows(df, intv, 30, 30)
        model = ARIMAModel(params={"stepwise": True, "suppress_warnings": True},
                           seasonality=declared("D"))
        model.fit(splits.train_df)
        clone = model.clone_fresh()
        assert clone._fixed_order == model._fixed_order
        assert clone._fixed_seasonal_order == model._fixed_seasonal_order
        assert clone._fit_result is None

    def test_seasonal_order_is_four_tuple(self):
        from its2s.models.arima import ARIMAModel
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1101)
        splits = _windows(df, intv, 30, 30)
        model = ARIMAModel(params={"stepwise": True, "suppress_warnings": True},
                           seasonality=declared("D", "weekly"))
        model.fit(splits.train_df)
        assert isinstance(model._fixed_seasonal_order, tuple)
        assert len(model._fixed_seasonal_order) == 4

    def test_with_covariates(self):
        from its2s.models.arima import ARIMAModel
        df, intv, _, cov_cols = make_series_with_covariates(seed=1102)
        splits = _windows(df, intv, 365, 365)
        model = ARIMAModel(params={"stepwise": True, "suppress_warnings": True},
                           seasonality=declared("D", "weekly"))
        fr = model.fit(splits.train_df, covariate_cols=cov_cols)
        pr = model.predict(splits.full_predict_df, covariate_cols=cov_cols)
        assert len(fr.fitted_values) == len(splits.train_df)
        assert len(pr.predicted) == len(splits.full_predict_df)

    def test_covariate_coefficient_recovered(self):
        # A covariate must reach the model at all four pmdarima calls: the
        # order search, the fixed-order refit used by the bootstrap, the
        # in-sample prediction and the forecast. pmdarima 2.x reads X= and
        # silently ignores any other keyword, so a misnamed argument fits
        # no covariate term and raises nothing.
        from its2s.models.arima import ARIMAModel
        rng = np.random.default_rng(1106)
        n, beta = 300, 5.0
        x = rng.normal(0, 1, n)
        df = pd.DataFrame({
            "ds": pd.date_range("2021-01-01", periods=n, freq="D"),
            "y": 20 + beta * x + rng.normal(0, 1, n),
            "x": x,
        })
        train, future = df.iloc[:250], df.iloc[250:]
        params = {"stepwise": True, "suppress_warnings": True}

        def check(model):
            fr = model.fit(train, covariate_cols=["x"])
            names = list(model._model.arima_res_.param_names)
            assert "x1" in names
            coef = model._model.params()[names.index("x1")]
            # Standard error is about 0.07 here; 0.3 is over four of them.
            assert abs(coef - beta) < 0.3
            # The in-sample fit carries the covariate: residual sd near the
            # noise sd of 1, against about 5 without it.
            assert np.std(fr.residuals) < 1.5
            # The forecast moves by the coefficient when the covariate's
            # future values move by one.
            shifted = future.assign(x=future["x"] + 1.0)
            base = model.predict(future, covariate_cols=["x"]).predicted
            moved = model.predict(shifted, covariate_cols=["x"]).predicted
            np.testing.assert_allclose(moved - base, coef, rtol=1e-6)

        searched = ARIMAModel(params=params, seasonality=declared("D"))
        check(searched)
        # The fixed-order path, as a bootstrap replication refits.
        refit = searched.clone_fresh()
        check(refit)
        assert refit._fixed_order == searched._fixed_order

    def test_class_without_a_declaration_raises(self):
        # Replaces the standalone irregular-dates fallback: since P11.04.02 a
        # family never resolves its own m, so there is nothing to fall back
        # from; the declaration is required at construction (spec 4.3).
        from its2s.models.arima import ARIMAModel
        with pytest.raises(TypeError, match="needs a Seasonality"):
            ARIMAModel(params={}, seasonality=None)



# ===================================================================
# ProphetXGB-Specific Unit Tests
# ===================================================================
class TestProphetXGBSpecific:
    """Tests for ProphetXGBHybridModel behaviors not shared with other models."""

    def test_prophet_and_xgb_objects_stored_after_fit(self):
        from its2s.models.prophet_xgb import ProphetXGBHybridModel
        from prophet import Prophet
        from xgboost import XGBRegressor
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1200)
        splits = _windows(df, intv, 30, 30)
        model = ProphetXGBHybridModel(params={}, seasonality=declared("D", "weekly"))
        _run_quiet(model.fit, splits.train_df)
        assert isinstance(model._prophet, Prophet)
        assert isinstance(model._xgb, XGBRegressor)

    def test_clone_clears_prophet_and_xgb(self):
        from its2s.models.prophet_xgb import ProphetXGBHybridModel
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1201)
        splits = _windows(df, intv, 30, 30)
        model = ProphetXGBHybridModel(params={}, seasonality=declared("D", "weekly"))
        _run_quiet(model.fit, splits.train_df)
        clone = model.clone_fresh()
        assert clone._prophet is None
        assert clone._xgb is None
        assert clone._fit_result is None

    def test_residuals_near_zero_mean_on_long_series(self):
        from its2s.models.prophet_xgb import ProphetXGBHybridModel
        df, intv, _ = make_daily_series(n_pre=730, n_post=180, seed=1202)
        splits = _windows(df, intv, 180, 180)
        model = ProphetXGBHybridModel(params={}, seasonality=declared("D", "weekly"))
        fr = _run_quiet(model.fit, splits.train_df)
        assert abs(np.mean(fr.residuals)) < 5.0

    def test_with_covariates(self):
        from its2s.models.prophet_xgb import ProphetXGBHybridModel
        df, intv, _, cov_cols = make_series_with_covariates(seed=1203)
        splits = _windows(df, intv, 365, 365)
        model = ProphetXGBHybridModel(params={}, seasonality=declared("D", "weekly"))
        fr = _run_quiet(model.fit, splits.train_df, covariate_cols=cov_cols)
        pr = _run_quiet(model.predict, splits.full_predict_df, covariate_cols=cov_cols)
        assert len(fr.fitted_values) == len(splits.train_df)
        assert len(pr.predicted) == len(splits.full_predict_df)



# ===================================================================
# NeuralProphet-Specific Unit Tests
# ===================================================================
@pytest.mark.skipif(not _has_neuralprophet(), reason="neuralprophet not installed")
class TestNeuralProphetSpecific:
    """Tests for NeuralProphetModel behaviors not shared with other models."""

    def test_model_state_none_before_fit(self):
        from its2s.models.neuralprophet import NeuralProphetModel
        model = NeuralProphetModel(params=_NP_FAST_PARAMS, seasonality=declared("D"))
        assert model._model is None
        assert model._fit_result is None

    def test_declaration_reaches_library(self):
        """Replaces "auto reaches the library unresolved" (GH #60, D-057): since
        P11.04.02 the declaration fixes every fit (GH #74), so the library is
        handed exactly the declared cycles and never "auto"."""
        from its2s.models.neuralprophet import NeuralProphetModel
        np_model = NeuralProphetModel(
            params={}, seasonality=declared("D", "weekly"))._build_model()
        assert np_model.config_seasonality.periods["weekly"].arg is True
        assert np_model.config_seasonality.periods["yearly"].arg is False

    def test_clone_clears_model_attribute(self):
        from its2s.models.neuralprophet import NeuralProphetModel
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1400)
        splits = _windows(df, intv, 30, 30)
        model = NeuralProphetModel(params=_NP_FAST_PARAMS, seasonality=declared("D"))
        _run_quiet(model.fit, splits.train_df)
        clone = model.clone_fresh()
        assert clone._model is None
        assert clone._fit_result is None

    def test_fitted_residuals_nan_only_for_ar_warmup(self):
        """AR warmup produces NaN for the first n_lags rows; rest should be finite."""
        from its2s.models.neuralprophet import NeuralProphetModel
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1401)
        splits = _windows(df, intv, 30, 30)
        model = NeuralProphetModel(params=_NP_FAST_PARAMS, seasonality=declared("D"))
        fr = _run_quiet(model.fit, splits.train_df)
        finite_mask = np.isfinite(fr.residuals)
        n_lags = _NP_FAST_PARAMS["n_lags"]
        # Rows after the AR warmup period must be finite.
        assert finite_mask[n_lags:].mean() > 0.9

    def test_fitted_plus_residuals_eq_actual_finite_rows(self):
        """fitted + residuals == actual for all finite (non-warmup) rows."""
        from its2s.models.neuralprophet import NeuralProphetModel
        df, intv, _ = make_short_series(n_pre=180, n_post=30, seed=1402)
        splits = _windows(df, intv, 30, 30)
        model = NeuralProphetModel(params=_NP_FAST_PARAMS, seasonality=declared("D"))
        fr = _run_quiet(model.fit, splits.train_df)
        reconstructed = fr.fitted_values + fr.residuals
        actual = splits.train_df["y"].values
        finite_mask = np.isfinite(reconstructed)
        assert finite_mask.sum() > 0
        np.testing.assert_allclose(
            reconstructed[finite_mask], actual[finite_mask], rtol=1e-4, atol=1e-4)

    def test_residuals_near_zero_mean_ignoring_nan(self):
        from its2s.models.neuralprophet import NeuralProphetModel
        df, intv, _ = make_daily_series(n_pre=730, n_post=180, seed=1403)
        splits = _windows(df, intv, 180, 180)
        model = NeuralProphetModel(params=_NP_FAST_PARAMS, seasonality=declared("D"))
        fr = _run_quiet(model.fit, splits.train_df)
        assert abs(np.nanmean(fr.residuals)) < 20.0

    def test_with_covariates(self):
        from its2s.models.neuralprophet import NeuralProphetModel
        df, intv, _, cov_cols = make_series_with_covariates(seed=1404)
        splits = _windows(df, intv, 365, 365)
        model = NeuralProphetModel(params=_NP_FAST_PARAMS, seasonality=declared("D"))
        fr = _run_quiet(model.fit, splits.train_df, covariate_cols=cov_cols)
        pr = _run_quiet(model.predict, splits.full_predict_df, covariate_cols=cov_cols)
        assert len(fr.fitted_values) == len(splits.train_df)
        assert len(pr.predicted) == len(splits.full_predict_df)



# ===================================================================
# Shared time-feature helper (D-091)
# ===================================================================
class TestMakeTimeFeatures:
    """Direct unit test of its2s.models.utils.make_time_features.

    Replaces test_prophet_time_features_are_consistent, deleted with the
    prophet_then_xgb retirement (D-091). That test was already vacuous: both
    Prophet modules aliased THE SAME utils object, so it compared a function's
    output to itself. This asserts the helper's actual contract instead.
    """

    def test_columns_values_and_index(self):
        from its2s.models.utils import make_time_features
        # Starts on a Friday and stays inside January, so `month` is constant;
        # the span deliberately crosses an ISO-week boundary (2020 week 53 -> 1).
        df = pd.DataFrame(
            {"ds": pd.date_range("2021-01-01", periods=10, freq="D")},
            index=range(100, 110),
        )
        out = make_time_features(df)

        assert list(out.columns) == ["day_of_week", "day_of_year", "month", "week_of_year"]
        # The input index is preserved, so callers can concat without realigning.
        assert list(out.index) == list(df.index)
        # 2021-01-01 was a Friday: pandas dayofweek is Monday=0, so Friday=4.
        assert out["day_of_week"].tolist() == [4, 5, 6, 0, 1, 2, 3, 4, 5, 6]
        assert out["day_of_year"].tolist() == list(range(1, 11))
        assert out["month"].unique().tolist() == [1]
        # ISO weeks: 2021-01-01 falls in ISO week 53 OF 2020, rolling to 1 on the 4th.
        assert out["week_of_year"].tolist() == [53, 53, 53, 1, 1, 1, 1, 1, 1, 1]
        assert out["week_of_year"].dtype.kind == "i"

    def test_accepts_a_custom_date_col_and_string_dates(self):
        from its2s.models.utils import make_time_features
        df = pd.DataFrame({"date": ["2021-03-14", "2021-03-15"]})
        out = make_time_features(df, date_col="date")
        assert out["month"].tolist() == [3, 3]
        assert out["day_of_week"].tolist() == [6, 0]


# ===================================================================
# Main entry point
# ===================================================================
if __name__ == "__main__":
    import sys
    exit_code = pytest.main([__file__, "-v", "--tb=short"] + sys.argv[1:])
    sys.exit(exit_code)
