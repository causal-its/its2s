# Description: The five calls deliver every declared covariate to the model.
#   A stand-in family records each fit, forecast and in-sample call it
#   receives -- the screening fits, the check, the final fit, step 4's point
#   forecast and in-sample values, and every bootstrap refit -- and the test
#   asserts that each call was handed exactly the declared covariate columns,
#   with the values of the rows it covers. This guards the wiring between the
#   steps for any family; whether a real family then uses a covariate it is
#   handed is tested per family in test_models.py.
# Usage: pytest tests/test_covariate_delivery.py
# Dependencies: pytest, numpy, pandas

import contextlib
import io
import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest

import its2s.check as check_module
import its2s.final_fit as final_fit
import its2s.fit_record as fit_record
import its2s.screening as screening
from its2s import (Design, DesignWarning, EstimateWarning, check_selected_model,
                   declare_design, estimate_excess, fit_final_model, screen_models)
from its2s.models.base import FitResult, PredictionResult
from its2s.models.families import FAMILIES

from test_design import EVENT

COVARIATES = ["temperature", "holiday"]
H = 6
N_REPLICATIONS = 12


def _frame(seed=7):
    """201 weekly rows (181 before the event) with two covariates whose values
    differ on every row, so a row read from the wrong date is detectable."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=201, freq="W-MON")
    return pd.DataFrame({
        "week": dates,
        "deaths": rng.poisson(100, len(dates)).astype(float),
        "temperature": 15 + rng.normal(0, 5, len(dates)),
        "holiday": rng.integers(0, 2, len(dates)).astype(float) + np.arange(len(dates)) * 1e-3,
    })


def _recording_family(calls):
    """A stand-in family with everything the five calls use. Every fit,
    predict and in_sample appends (kind, covariate_cols, the rows' dates and
    covariate values) to calls."""

    class Recording:
        spec = FAMILIES["prophet_xgb"]
        _libraries = ()

        def __init__(self, params, seasonality):
            self.params = params
            self.seasonality = seasonality
            self.level = 0.0

        def _record(self, kind, df, date_col, covariate_cols):
            cols = None if covariate_cols is None else list(covariate_cols)
            values = df[cols].to_numpy(dtype=float).copy() if cols else None
            calls.append((kind, cols, df[date_col].to_numpy().copy(), values))

        def fit(self, train_df, target_col="y", date_col="ds", covariate_cols=None):
            self._record("fit", train_df, date_col, covariate_cols)
            y = train_df[target_col].to_numpy(dtype=float)
            self.level = float(np.mean(y))
            fitted = np.full(len(y), self.level)
            return FitResult(fitted_values=fitted, residuals=y - fitted,
                             metadata={"order": (0, 0, 0), "seasonal_order": (0, 0, 0, 0)})

        def predict(self, target_df, target_col="y", date_col="ds", covariate_cols=None):
            self._record("predict", target_df, date_col, covariate_cols)
            return PredictionResult(dates=target_df[date_col].to_numpy(),
                                    predicted=np.full(len(target_df), self.level))

        def in_sample(self, fit_df, target_col="y", date_col="ds", covariate_cols=None):
            self._record("in_sample", fit_df, date_col, covariate_cols)
            return np.full(len(fit_df), self.level)

        def clone_fresh(self):
            return type(self)(params=self.params, seasonality=self.seasonality)

        def startup_rows(self):
            return 0

        def seasonal_components(self):
            return {"recording": True}

        def save(self, directory):
            os.makedirs(directory, exist_ok=True)
            with open(os.path.join(directory, "level.json"), "w") as fh:
                json.dump({"level": self.level}, fh)

        @classmethod
        def load(cls, directory):
            with open(os.path.join(directory, "level.json")) as fh:
                model = cls(params=None, seasonality=None)
                model.level = json.load(fh)["level"]
            return model

    return Recording


@pytest.fixture
def calls(monkeypatch):
    log = []
    cls = _recording_family(log)
    for module in (screening, check_module, final_fit, fit_record):
        monkeypatch.setattr(module, "load_family_class", lambda name: cls)
    return log


def _run_five_calls(tmp, df):
    d = Design(df, date_col="week", outcome_col="deaths", event_date=EVENT, horizon=H,
               seed=42, output_dir=str(tmp), series_label="covariates",
               covariate_cols=COVARIATES)
    d.set_seasonality(cycles=["annual"])
    d.add_split("sp1", train_obs=129, test_obs=52, primary=True)
    d.add_cv("cv1", n_folds=3, fold_eval_obs=6)
    d.add_family("prophet_xgb", n_trials=3)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", DesignWarning)
        warnings.simplefilter("ignore", EstimateWarning)
        declared = declare_design(d)
        cands = screen_models(declared, data=df)
        check = check_selected_model(cands, "prophet_xgb/sp1/cv1", data=df)
        fit = fit_final_model(check, data=df)
        return estimate_excess(fit, data=df, n_replications=N_REPLICATIONS)


def test_every_call_is_handed_the_declared_covariates(tmp_path, calls):
    df = _frame()
    _run_five_calls(tmp_path, df)
    kinds = [kind for kind, *_ in calls]
    # The step-4 bootstrap alone refits and forecasts once per replication.
    assert kinds.count("fit") > N_REPLICATIONS
    assert kinds.count("predict") > N_REPLICATIONS
    assert "in_sample" in kinds
    by_date = df.set_index("week")[COVARIATES]
    for kind, cols, dates, values in calls:
        assert cols == COVARIATES, f"a {kind} call was handed {cols}"
        np.testing.assert_array_equal(values, by_date.loc[dates].to_numpy(dtype=float),
                                      err_msg=f"a {kind} call read covariates off its rows")
