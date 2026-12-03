# Quick Start

`its2s` estimates the effect of an event on a time series by forecasting what the
series would have done without the event (the counterfactual) and comparing the
observed values against that forecast. The analysis is five calls, made one at a
time, in a fixed order:

| step | call | what it does |
|------|------|--------------|
| 0 | `declare_design` | checks the whole analysis you declared and seals it to disk before any model is fit |
| 1 | `screen_models` | scores the candidate models on the training window only |
| 2 | `check_selected_model` | checks the ONE candidate you choose against the test window, once; a failure ends the analysis |
| 3 | `fit_final_model` | refits that candidate on all pre-event data |
| 4 | `estimate_excess` | forecasts the post-event window and reports the excess with intervals |

Each call takes the record the previous one returned, so the order cannot be
skipped: a failed check never produces the record that step 3 needs.

## A complete run on simulated data

The script below builds five years of weekly counts with an annual cycle and adds
about 15 percent to the last three weeks, the "event". It then runs all five steps.
It takes a few minutes, most of it in step 4's bootstrap.

```python
import logging

import cmdstanpy
import numpy as np
import pandas as pd
import its2s

# Prophet's fitting library logs two lines per fit; keep only its warnings.
# get_logger() runs its one-time setup now, which would otherwise reset the level.
cmdstanpy.utils.get_logger().setLevel(logging.WARNING)

# Five years of weekly counts with an annual cycle; the last three weeks are
# raised by about 15 percent.
rng = np.random.default_rng(1)
weeks = pd.date_range("2021-01-04", periods=5 * 52 + 3, freq="W-MON")
t = np.arange(len(weeks))
baseline = 200 + 0.1 * t + 25 * np.sin(2 * np.pi * t / 52.18)
event_date = weeks[-3]
deaths = rng.poisson(baseline * np.where(weeks >= event_date, 1.15, 1.0))
df = pd.DataFrame({"week": weeks, "deaths": deaths})

# Step 0: declare the analysis.
design = its2s.Design(
    df, date_col="week", outcome_col="deaths",
    event_date=event_date, horizon=3, seed=42,
    output_dir="results/", series_label="quickstart",
)
design.set_seasonality(cycles=["annual"])
design.add_split("sp1", test_obs=52, primary=True)
design.add_cv("cv1", n_folds=3, fold_eval_obs=3)
design.add_family("prophet_xgb", n_trials=10)

declared = its2s.declare_design(design)                   # step 0
candidates = its2s.screen_models(declared, data=df)       # step 1
check = its2s.check_selected_model(                       # step 2
    candidates, candidate_id="prophet_xgb/sp1/cv1", data=df)
fit = its2s.fit_final_model(check, data=df)               # step 3
result = its2s.estimate_excess(fit, data=df, n_replications=200)   # step 4

print(result.excess_table())
```

What each piece of the declaration means:

- `event_date` is the first date of the post-event window, and `horizon=3` is the
  number of observations after it over which the effect is estimated (H). Neither
  has a default.
- `add_split("sp1", test_obs=52, primary=True)` holds back the last 52 pre-event
  weeks as the **test window**. Everything before it is the **training window**. See
  [Declaring the design](data_prep.md) for the three windows.
- `add_cv("cv1", n_folds=3, fold_eval_obs=3)` scores each model on three
  forward-chaining folds inside the training window, each forecasting 3 weeks, the
  same distance as H.
- `add_family("prophet_xgb", n_trials=10)` screens the Prophet-plus-XGBoost family
  with 10 hyperparameter trials. Ten keeps this example quick; a real analysis uses
  more (the starter design uses 100).
- `seed=42` is the master seed. Every random draw in the analysis derives from it.

Every step prints a report and writes its record under `results/quickstart/`. The
[output guide](output_guide.md) lists every file.

!!! warning "Intervals are not validated"
    The coverage of the intervals `estimate_excess` reports has not been validated,
    and they are known to undercover: a 95% interval contains the true excess less
    often than 95% of the time. Every record, report and table labels them this way.
    Treat them as a rough indication of spread, not as calibrated uncertainty.

## What the reports tell you

- **Step 0** prints the resolved design: the exact dates of every window, how many
  annual cycles each window covers, the folds, the check origins and the derived
  seeds. Read it before going on; it is what you are committing to.
- **Step 1** prints a candidate index with each candidate's verdict on the screening
  criteria S1 to S5. It is **not a ranking**: the package never picks a winner. You
  read the index and hand one `candidate_id` to step 2. See
  [Screening and the check](model_selection.md).

  In this example the one candidate fails S3: when we ran it, its cross-validation
  error was nearly three times its error on the training data it was fit to, above
  the threshold of 2.0. That is typical of `prophet_xgb`, which fits its own training
  data far more closely than it forecasts. The screening criteria inform your choice
  and block nothing, so the run goes on to step 2, whose check is the one that can
  end the analysis. Here it passes.
- **Step 2** prints PASS or FAIL against the check criteria C1 to C3. After it the
  test window is spent: a second check under the same `series_label` is refused. See
  [Reading the check](diagnostics.md).
- **Step 4** prints the observed total, the forecast total, the excess and the
  percent excess for the post-event window and each declared sub-period.

## Choosing the horizon

The horizon H is the most consequential number in the declaration, and the package
gives it no default.

- **It follows the expected timing of the effect.** A heat wave that kills within
  days needs a short H; an effect that builds over months needs a long one.
- **A long horizon risks extrapolation bias.** The counterfactual is a forecast, and
  forecast error grows with distance. Over a long H, a small error in the model's
  trend accumulates into a large error in the total excess.
- **A short horizon loses precision and cannot see late effects.** Fewer post-event
  observations mean a noisier total, and an effect that builds slowly or arrives
  late falls outside the window altogether.
- **The pre-event length bounds it.** Step 2 checks the model by forecasting H steps
  from several origins inside the test window, so the model is validated at the
  same distance it is used at. The test window, and the training window behind it,
  have to be long enough to support that.

Set the fold horizon (`fold_eval_obs`) close to H, so the models are tuned at the
distance they will be used at. Screening criterion S5 measures this.

## Your own data

The data is a pandas DataFrame with one row per observation: a date column and a
numeric outcome column, on a regular grid (daily, weekly, monthly, quarterly) with
no gaps and no missing values. Name the columns in `Design`:

```python
design = its2s.Design(
    df, date_col="date", outcome_col="count",
    event_date="2021-06-26", horizon=3, seed=2021,
    output_dir="results/", series_label="pnw_heat_2021",
)
```

Covariates enter the models beside the outcome:

```python
design = its2s.Design(
    df, date_col="date", outcome_col="count",
    event_date="2021-06-26", horizon=3, seed=2021,
    output_dir="results/", series_label="pnw_heat_2021_cov",
    covariate_cols=["temperature"],
)
```

A covariate must be present on every row, including the post-event window, because
the counterfactual forecast needs it there.

## A starter design

`Design.starter` builds a first design with one split, one cross-validation design
and one family, and prints the three calls it made, so you see what you would
otherwise type:

```python
design = its2s.Design.starter(
    df, date_col="week", outcome_col="deaths",
    event_date=event_date, horizon=3, seed=42,
    output_dir="results/", series_label="quickstart_starter",
)
```

The record notes that the starter was used. It is a convenience, not a recommended
design; change it with the usual methods before declaring.

## Where next

- [Declaring the design](data_prep.md): the windows, splits, folds, seasonality and
  sub-periods.
- [Screening and the check](model_selection.md): the criteria, and choosing a
  candidate.
- [Output guide](output_guide.md): every file each step writes.
- [Full workflow notebook](tutorials/step6_full_workflow.ipynb): the five calls in a
  notebook, with `explore` and the design figure.
