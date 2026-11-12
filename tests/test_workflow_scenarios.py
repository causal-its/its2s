# Description: The five calls run end to end on the real families (arima,
#   prophet_xgb) across data shapes: daily, weekly, monthly and quarterly
#   series, covariates, count data, outliers, a very short series and a large
#   effect; a planted effect (positive, null, negative) is recovered; ARIMA
#   carries the seasonal period its declaration implies (m = 52, 12, 4); a
#   series with missing values is refused at step 0 and a constant series
#   fails its check, so no model is fit.
#   Each chain checks the selected candidate at a horizon the check's four
#   origins allow on that series (the test window holds 4 x H rows), with
#   C1-C3 loosened to 100 so the test isolates the chain's arithmetic and
#   effect recovery from the check's verdict. Every completed chain is checked
#   for its rows (the first H post-event dates, observed read from them) and
#   its arithmetic (excess = observed - forecast, total = sum of steps); the
#   detection tests bound the total within a factor of two of the planted one. No interval
#   coverage is asserted: every interval is labelled not validated.
#   neuralprophet is not run here: steps 0 to 4 refuse it while it is
#   withheld; its direct model tests are in test_models.py.
# Usage: pytest tests/test_workflow_scenarios.py    (-m "not slow" skips recovery)
# Dependencies: pytest, numpy, pandas, pmdarima, prophet, xgboost

import contextlib
import io
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from its2s import (Design, DesignError, DesignWarning, EstimateWarning, FitError,
                   check_selected_model, declare_design, estimate_excess, fit_final_model,
                   screen_models)
from its2s.fitting import seasonality_of
from its2s.models.families import arima_period

from conftest import (make_constant_series, make_count_series, make_daily_series,
                      make_missing_data_series, make_monthly_series, make_outlier_series,
                      make_quarterly_series, make_series_with_covariates,
                      make_short_series, make_weekly_series)

pytestmark = [pytest.mark.filterwarnings("ignore::FutureWarning"),
              pytest.mark.filterwarnings("ignore::UserWarning")]

FAMILIES = ("arima", "prophet_xgb")
# The same, with the arima case marked slow: on these series it takes one and
# a half to four minutes, which the fast CI job cannot carry. The slow job runs it.
FAMILIES_ARIMA_SLOW = (pytest.param("arima", marks=pytest.mark.slow), "prophet_xgb")
# Search budget per candidate, and replications per estimate: enough to form
# an interval, few enough to keep a refit per replication affordable. The
# recovery tests use the old harness's 50.
N_TRIALS = 2
N_REP = 20
N_REP_RECOVERY = 50
# Thresholds no candidate fails, so every chain reaches its estimate.
LOOSE = {"C1": 100.0, "C2": 100.0, "C3": 100.0}

# A horizon the four check origins allow on each fixture's pre-event rows, the
# same for both families. Weekly is the largest ARIMA allows: 156 rows, and a
# seasonal ARIMA at m = 52 needs every fold to train on at least 2m = 104 rows,
# so 156 - 4H - 2 x (H // 4) >= 104 gives 11; at 13 the training window is
# exactly 104 rows before any fold holds rows back. The others are below the
# largest the declaration would accept.
H_DAILY, H_WEEKLY, H_MONTHLY, H_QUARTERLY, H_SHORT = 28, 11, 3, 1, 7

# The cycles each family declares, by series: what the old "auto" defaults
# resolved to on these fixtures. ARIMA carries one cycle and cannot carry the
# annual cycle on a daily series.
DAILY = {"arima": ["weekly"], "prophet_xgb": ["weekly", "annual"]}
DAILY_SHORT = {"arima": None, "prophet_xgb": ["weekly"]}
ANNUAL = {"arima": ["annual"], "prophet_xgb": ["annual"]}


@contextlib.contextmanager
def _quiet():
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", DesignWarning)
        warnings.simplefilter("ignore", EstimateWarning)
        yield


def _declare(tmp, df, event, family, H, cycles, covariates=None):
    """Step 0 on df: one split whose test window holds the four check
    origins (4 x H rows), two folds, one family."""
    n_pre = int((df["ds"] < pd.Timestamp(event)).sum())
    d = Design(df, date_col="ds", outcome_col="y", event_date=str(pd.Timestamp(event).date()),
               horizon=H, seed=42, output_dir=str(tmp), series_label="scenario",
               covariate_cols=covariates)
    d.set_seasonality(cycles=cycles)
    d.add_split("sp1", train_obs=n_pre - 4 * H, test_obs=4 * H, primary=True)
    d.add_cv("cv1", n_folds=2, fold_eval_obs=max(H // 4, 2))
    d.add_family(family, n_trials=N_TRIALS)
    with _quiet():
        return declare_design(d)


def _chain(tmp, df, event, family, H, cycles, covariates=None, n_replications=N_REP):
    """declare -> screen -> check (loosened) -> fit -> estimate."""
    declared = _declare(tmp, df, event, family, H, cycles, covariates)
    with _quiet():
        cands = screen_models(declared, data=df)
        check = check_selected_model(cands, f"{family}/sp1/cv1", data=df, **LOOSE)
        fit = fit_final_model(check, data=df)
        est = estimate_excess(fit, data=df, n_replications=n_replications)
    return SimpleNamespace(check=check, fit=fit, estimate=est, df=df, event=event)


def _mean_step_excess(est):
    return float(np.mean([s["excess"] for s in est.per_step]))


def _total_excess(est):
    return est.periods[0]["excess"]


def _assert_complete(run, H):
    """The chain estimated every post-event step, with finite numbers, on the
    right rows and with the right arithmetic."""
    est = run.estimate
    assert run.check.verdict == "PASS"
    assert len(est.per_step) == H
    for s in est.per_step:
        assert np.isfinite([s["observed"], s["forecast"], s["excess"],
                            s["excess_lo"], s["excess_hi"]]).all()
        assert s["excess_lo"] <= s["excess_hi"]
    # The steps are the first H post-event rows, and observed is read from them.
    post = run.df[run.df["ds"] >= pd.Timestamp(run.event)].head(H)
    assert [s["date"] for s in est.per_step] == [d.date().isoformat() for d in post["ds"]]
    observed = np.array([s["observed"] for s in est.per_step])
    np.testing.assert_allclose(observed, post["y"].to_numpy(dtype=float))
    # Excess is observed minus forecast, and the total is the sum of the steps.
    excess = np.array([s["excess"] for s in est.per_step])
    forecast = np.array([s["forecast"] for s in est.per_step])
    np.testing.assert_allclose(excess, observed - forecast)
    assert est.periods[0]["n"] == H
    np.testing.assert_allclose(_total_excess(est), excess.sum())


def _data_finding(error, column):
    """The text of step 0's missing-values finding for column."""
    found = [f.message for f in error.errors
             if f.message.startswith(f"Column {column!r} has missing values")]
    assert len(found) == 1, [f.message for f in error.errors]
    return found[0]


def _expected_gaps(df, event, H, column):
    """'sp1 <window>: <n> (<first three dates>[ and k more])' for each window
    _declare cuts that has a missing value in column: training is every row
    before the test window, the test window the 4H rows before the event, the
    post-event window the H rows from it."""
    pre = df[df["ds"] < pd.Timestamp(event)]
    windows = (("training", pre.iloc[:len(pre) - 4 * H]), ("test", pre.iloc[len(pre) - 4 * H:]),
               ("post-event", df[df["ds"] >= pd.Timestamp(event)].iloc[:H]))
    parts = []
    for name, rows in windows:
        missing = rows.loc[rows[column].isna(), "ds"]
        if len(missing):
            first = ", ".join(d.date().isoformat() for d in missing[:3])
            more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
            parts.append(f"sp1 {name}: {len(missing)} ({first}{more})")
    return parts


def _assert_total_near_planted(est, effect, H, family):
    """The total excess is within a factor of two of the planted total: catches
    a sign error, a total scaled or summed over part of the window."""
    planted = effect * H
    total = _total_excess(est)
    assert 0.5 * planted < total < 2.0 * planted, (
        f"[{family}] expected near {planted:.1f}, got {total:.2f}")


# ===================================================================
# The chain on each data shape
# ===================================================================
class TestDataShapes:

    @pytest.mark.parametrize("family", FAMILIES_ARIMA_SLOW)
    def test_daily(self, family, tmp_path):
        df, event, _ = make_daily_series(intervention_effect=10.0, seed=2010)
        _assert_complete(_chain(tmp_path, df, event, family, H_DAILY, DAILY[family]), H_DAILY)

    @pytest.mark.parametrize("family", FAMILIES_ARIMA_SLOW)
    def test_weekly(self, family, tmp_path):
        df, event, _ = make_weekly_series(intervention_effect=5.0, seed=2011)
        _assert_complete(_chain(tmp_path, df, event, family, H_WEEKLY, ANNUAL[family]),
                         H_WEEKLY)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_monthly(self, family, tmp_path):
        df, event, _ = make_monthly_series(intervention_effect=10.0, seed=2012)
        _assert_complete(_chain(tmp_path, df, event, family, H_MONTHLY, ANNUAL[family]),
                         H_MONTHLY)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_quarterly(self, family, tmp_path):
        df, event, _ = make_quarterly_series(intervention_effect=15.0, seed=2013)
        _assert_complete(_chain(tmp_path, df, event, family, H_QUARTERLY, ANNUAL[family]),
                         H_QUARTERLY)

    @pytest.mark.parametrize("family", FAMILIES_ARIMA_SLOW)
    def test_chain_completes_with_covariates_declared(self, family, tmp_path):
        # The chain runs end to end with covariates and records them. That the
        # covariates reach every fit and forecast is tested in
        # test_covariate_delivery.py; that each family uses them, in
        # test_models.py (test_forecast_moves_with_a_covariate).
        df, event, _, covariates = make_series_with_covariates(seed=2014)
        run = _chain(tmp_path, df, event, family, H_DAILY, DAILY[family],
                     covariates=covariates)
        _assert_complete(run, H_DAILY)
        assert list(run.fit.handoff["data"]["covariate_cols"]) == covariates

    @pytest.mark.parametrize("family", FAMILIES)
    def test_count_data(self, family, tmp_path):
        df, event, _ = make_count_series(intervention_effect=5.0, seed=2015)
        _assert_complete(_chain(tmp_path, df, event, family, H_DAILY, DAILY[family]), H_DAILY)


# ===================================================================
# ARIMA carries the seasonal period its declaration implies
# ===================================================================
class TestARIMASeasonalPeriod:

    @pytest.mark.parametrize("make, seed, effect, H, m", [
        pytest.param(make_weekly_series, 1103, 5.0, H_WEEKLY, 52, id="weekly_m52",
                     marks=pytest.mark.slow),
        pytest.param(make_monthly_series, 1104, 10.0, H_MONTHLY, 12, id="monthly_m12"),
        pytest.param(make_quarterly_series, 1105, 15.0, H_QUARTERLY, 4, id="quarterly_m4"),
    ])
    def test_annual_cycle_sets_m(self, make, seed, effect, H, m, tmp_path):
        df, event, _ = make(intervention_effect=effect, seed=seed)
        run = _chain(tmp_path, df, event, "arima", H, ["annual"])
        _assert_complete(run, H)
        assert arima_period(seasonality_of(run.fit.handoff)) == m
        assert run.fit.model()._fixed_seasonal_order[3] == m


# ===================================================================
# Inputs the old harness tolerated
# ===================================================================
class TestRobustness:

    @pytest.mark.parametrize("family", FAMILIES)
    def test_missing_values_are_refused_at_step_0(self, family, tmp_path):
        df, event, _ = make_missing_data_series(seed=3010)
        with pytest.raises(DesignError, match="missing values inside declared windows") as e:
            _declare(tmp_path, df, event, family, H_DAILY, DAILY[family])
        assert not any(tmp_path.iterdir())
        # The refusal names, for each window, how many values are missing and
        # the first of them, counted here from the data itself.
        message = _data_finding(e.value, "y")
        for part in _expected_gaps(df, event, H_DAILY, "y"):
            assert part in message, f"expected {part!r} in {message!r}"

    @pytest.mark.parametrize("family", FAMILIES)
    def test_a_missing_covariate_value_is_refused_at_step_0(self, family, tmp_path):
        df, event, _, covariates = make_series_with_covariates(seed=2014)
        pre = df.index[df["ds"] < pd.Timestamp(event)]
        df.loc[pre[-10], "temperature"] = np.nan  # a row inside the test window
        with pytest.raises(DesignError, match="missing values inside declared windows") as e:
            _declare(tmp_path, df, event, family, H_DAILY, DAILY[family], covariates)
        assert not any(tmp_path.iterdir())
        message = _data_finding(e.value, "temperature")
        assert _expected_gaps(df, event, H_DAILY, "temperature") == [
            f"sp1 test: 1 ({df.loc[pre[-10], 'ds'].date().isoformat()})"]
        assert f"sp1 test: 1 ({df.loc[pre[-10], 'ds'].date().isoformat()})" in message

    @pytest.mark.parametrize("family", FAMILIES)
    def test_very_short_series(self, family, tmp_path):
        df, event, _ = make_short_series(n_pre=90, n_post=30, seed=3011)
        _assert_complete(_chain(tmp_path, df, event, family, H_SHORT, DAILY_SHORT[family]),
                         H_SHORT)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_outlier_data(self, family, tmp_path):
        df, event, _ = make_outlier_series(seed=3012)
        _assert_complete(_chain(tmp_path, df, event, family, H_DAILY, DAILY[family]), H_DAILY)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_constant_series_fails_its_check_and_is_not_fit(self, family, tmp_path):
        df, event, _ = make_constant_series(value=50.0)
        declared = _declare(tmp_path, df, event, family, H_DAILY, DAILY_SHORT[family])
        with _quiet():
            cands = screen_models(declared, data=df)
            check = check_selected_model(cands, f"{family}/sp1/cv1", data=df, **LOOSE)
        assert check.verdict == "FAIL"
        # The fail is the benchmark's, not the model's: a series that never varies
        # gives the seasonal naive zero error, so C1's ratio cannot be formed.
        c1 = check.to_dict()["criteria"]["C1"]
        assert c1["verdict"] == "n/a"
        assert "the seasonal naive's error is zero" in c1["reason"]
        with _quiet(), pytest.raises(FitError, match="FAILED"):
            fit_final_model(check, data=df)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_large_intervention_effect(self, family, tmp_path):
        df, event, _ = make_daily_series(intervention_effect=100.0, base_level=100.0,
                                         seed=3013)
        run = _chain(tmp_path, df, event, family, H_DAILY, DAILY[family])
        _assert_complete(run, H_DAILY)
        _assert_total_near_planted(run.estimate, 100.0, H_DAILY, family)


# ===================================================================
# A planted effect is recovered (slow)
# ===================================================================
class TestEffectRecovery:
    """Planted effects of +10, 0 and -8 per day on a daily series with an
    annual cycle and noise sd 5. 1,460 pre-event days keep the training
    window well over two annual cycles, so the cycle is not read as effect.
    Bounds are on the mean excess per post-event day."""

    @pytest.mark.slow
    @pytest.mark.parametrize("family", FAMILIES)
    def test_known_positive_effect_recovery(self, family, tmp_path):
        df, event, _ = make_daily_series(n_pre=1460, intervention_effect=10.0,
                                         noise_sd=5.0, seed=4010)
        run = _chain(tmp_path, df, event, family, H_DAILY, DAILY[family],
                     n_replications=N_REP_RECOVERY)
        mean = _mean_step_excess(run.estimate)
        assert 3.0 < mean < 20.0, f"[{family}] expected near 10.0, got {mean:.2f}"

    @pytest.mark.slow
    @pytest.mark.parametrize("family", FAMILIES)
    def test_null_effect_near_zero(self, family, tmp_path):
        df, event, _ = make_daily_series(n_pre=1460, intervention_effect=0.0,
                                         noise_sd=5.0, seed=4011)
        run = _chain(tmp_path, df, event, family, H_DAILY, DAILY[family],
                     n_replications=N_REP_RECOVERY)
        mean = _mean_step_excess(run.estimate)
        assert abs(mean) < 8.0, f"[{family}] expected near 0, got {mean:.2f}"

    @pytest.mark.slow
    @pytest.mark.parametrize("family", FAMILIES)
    def test_negative_effect_recovery(self, family, tmp_path):
        df, event, _ = make_daily_series(n_pre=1460, intervention_effect=-8.0,
                                         noise_sd=5.0, seed=4012)
        run = _chain(tmp_path, df, event, family, H_DAILY, DAILY[family],
                     n_replications=N_REP_RECOVERY)
        mean = _mean_step_excess(run.estimate)
        assert -20.0 < mean < 0.0, f"[{family}] expected near -8.0, got {mean:.2f}"


# ===================================================================
# Both families on the same series
# ===================================================================
class TestFamiliesCompared:

    def test_all_families_produce_finite_forecasts(self, tmp_path):
        df, event, _ = make_daily_series(n_pre=365, n_post=90, intervention_effect=10.0,
                                         seed=5010)
        for family in FAMILIES:
            run = _chain(tmp_path / family, df, event, family, H_DAILY, DAILY_SHORT[family])
            forecast = np.array([s["forecast"] for s in run.estimate.per_step])
            assert len(forecast) == H_DAILY, f"[{family}] {len(forecast)} steps"
            assert np.isfinite(forecast).all(), f"[{family}] non-finite forecasts"

    def test_all_families_detect_large_positive_effect(self, tmp_path):
        df, event, _ = make_daily_series(n_pre=365, n_post=90, intervention_effect=20.0,
                                         seed=5011)
        for family in FAMILIES:
            run = _chain(tmp_path / family, df, event, family, H_DAILY, DAILY_SHORT[family])
            _assert_total_near_planted(run.estimate, 20.0, H_DAILY, family)
