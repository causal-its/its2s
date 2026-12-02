# Output guide

Every step writes automatically, under `output_dir/series_label/`, one directory per
step. Nothing has to be saved by hand, and nothing is timestamped into a path: the
`series_label` you choose is the name of the analysis, and declaring again means a new
label.

```text
<output_dir>/<series_label>/
  00_design/      00-design.json  00-design_report.txt  00-design_plot.png
  01_screening/   01-candidates.json  01-candidates_report.txt
  02_check/       02-check.json  02-check_report.txt
  03_fit/         03-fit.json  03-model/
  04_estimate/    main/         04-estimate.json  04-estimate_report.txt
                                04-counterfactual.csv  04-excess_table.csv
                                04-counterfactual.png
                  <run_label>/  the same five files, one directory per step 4 run
```

Each step's files are written together, in one move, and made read-only. In every
directory the JSON file is the record and is canonical; the text report is rendered
from it and computes nothing of its own.

## Records

Each JSON record is **sealed**: it carries a hash of its own contents. Loading a record
whose contents no longer match the hash raises `SealError`, so an edited record cannot
be passed to the next step. Each record embeds the record before it, and each step
accepts only its predecessor's record type, which is how the order of the steps is
enforced.

Every step from 1 on also checks the data you pass it against the **data fingerprint**
sealed at step 0, a hash of the series' dates and values. The data is never copied into
the records.

A record can be reloaded in a later session, from the record file, its step directory
or, for steps 0 to 3, the label directory:

```python
declared = its2s.DesignRecord.load("results/quickstart")
candidates = its2s.CandidatesRecord.load("results/quickstart")
check = its2s.CheckRecord.load("results/quickstart")
fit = its2s.FitRecord.load("results/quickstart")
result = its2s.EstimateRecord.load("results/quickstart/04_estimate/main")
```

Every record has `report()`, which returns its text report, and `to_dict()`, which
returns the record as plain JSON values.

## Step 0: `00_design/`

- `00-design.json`: everything declared, both as typed and as resolved: the windows of
  every split with dates, counts and seasonal coverage; every fold of every
  combination; the check origins; the families and their resolved search spaces; the
  criteria and whether each threshold was defaulted; the derived seeds; the
  exploration boundary if `explore` was recorded; whether the starter was used; the
  declaration time; the data fingerprint; the package version.
- `00-design_report.txt`: the same, as the text `declare_design` printed.
- `00-design_plot.png`: the design figure, a timeline of folds, test window, origins
  and post-event window, above a count of how many folds used each date.
  `declared.figure()` redraws it.

## Step 1: `01_screening/`

- `01-candidates.json`: for every candidate, its best setting, every fold's RMSE and
  MASE, the in-sample error (and how many ARIMA start-up rows it leaves out), the
  search spread across trials, the default configuration's score, every criterion's
  value, threshold and verdict, and, for a candidate that failed to fit, its error and
  a traceback naming files and functions only, without folders or line numbers. Also the multiplicity: the number of
  candidates and of fits.
- `01-candidates_report.txt`: the candidate index and one table per combination.

## Step 2: `02_check/`

- `02-check.json`: the chosen candidate, the rationale, each origin's fit span and
  errors, each criterion's value, threshold, any override and verdict, the overall
  verdict, the count of prior checks on this data, whether the split was chosen after
  evidence, and the mark that the test window is spent.
- `02-check_report.txt`: the report described in [Reading the check](diagnostics.md).

## Step 3: `03_fit/`

- `03-fit.json`: the candidate, its sealed parameters, the rows it was fit on, and the
  hash of every model file.
- `03-model/`: the fitted model, in files specific to the family (for `prophet_xgb`,
  the Prophet and XGBoost models as JSON). `fit.model()` loads it, after checking each
  file against its hash.

## Step 4: `04_estimate/<run_label>/`

Step 4 is the one step that may run more than once under a label, for example at a
different interval level or for different sub-periods. Each run gets its own directory,
named by `run_label`. The first run is `main` by default; a second run needs a label
of its own, and an existing run label is refused.

```python
result90 = its2s.estimate_excess(fit, data=df, level=0.90, run_label="level90")
```

- `04-estimate.json`: the settings of the run, every per-step and per-period value
  with its interval, the declared sub-periods this run left out, the bootstrap's
  resolved settings and any failed replications, the caveats, and the provenance: the hash and path of the design, candidates, check
  and fit records.
- `04-estimate_report.txt`: the excess by period, the bootstrap settings, the caveats
  and the provenance.
- `04-counterfactual.csv`: one row per observation from the start of the series.
- `04-excess_table.csv`: one row per period.
- `04-counterfactual.png`: the observed series and the post-event counterfactual with
  its interval.

### `04-counterfactual.csv`

| column | meaning |
|--------|---------|
| `date` | the observation's date |
| `window` | `training`, `test` or `post_event` |
| `observed` | the observed outcome |
| `forecast` | the counterfactual forecast; empty before the event |
| `counterfactual_prediction95_lo`, `_hi` | the interval for the counterfactual |
| `excess` | observed minus forecast |
| `excess_prediction95_lo`, `_hi` | the interval for the excess |
| `excess_pct` | excess as a percentage of the forecast |
| `excess_pct_prediction95_lo`, `_hi` | the interval for the percent excess |

On every row before the event the forecast, interval and excess columns are empty:
step 4 forecasts the post-event window only. Interval columns name their type and
level in full, so a 90% confidence interval is `excess_confidence90_lo`.

### `04-excess_table.csv`

One row per period: `full_window`, the whole post-event window, and each declared
sub-period.

| column | meaning |
|--------|---------|
| `period`, `first`, `last`, `n` | the period's name, first and last dates (inclusive) and number of observations |
| `observed`, `forecast` | totals over the period |
| `excess`, `excess_prediction95_lo`, `_hi` | the total excess and its interval |
| `excess_pct`, `excess_pct_prediction95_lo`, `_hi` | the percent excess and its interval |
| `point_outside_interval` | True when the point estimate falls outside its own interval |
| `median_path_minus_point` | how far the median bootstrap path sits from the point estimate |

`result.excess_table()` returns the same table as a DataFrame. Totals and percent
excess are formed within each bootstrap path and then summarised across paths, so the
percent interval is not the excess interval divided by the forecast.

The last two columns are diagnostics. A point estimate outside its own interval, or a
median path far from it, means the bootstrap paths are shifted relative to the
forecast, and the interval should be read with that in mind.

## The intervals

!!! warning "Intervals are not validated"
    The coverage of these intervals has not been validated, and they are known to
    undercover: a 95% interval contains the true excess less often than 95% of the
    time. Every record, report, table and figure labels them this way.

Step 4 forms its intervals by a moving block bootstrap: it resamples blocks of the
final model's in-sample residuals, adds them to the fitted values to make new
pre-event series, refits the model on each, and forecasts the post-event window again.
The spread of those forecasts gives the interval. Three things are known to make it too
narrow:

- In-sample residuals understate forecast error, most for `prophet_xgb`, which fits its
  training data closely, and for differenced ARIMA at long horizons.
- The added noise is not propagated through the model's dynamics.
- The residual noise is pooled across seasons.

The arguments:

- `interval_type="prediction"` (the default) is the interval for the observed excess:
  it includes the noise of the post-event observations themselves.
  `"confidence"` is the interval for the expected excess, and is narrower.
- `level=0.95` and `n_replications=1000` are the defaults. Step 4 refits the model once
  per replication, so it takes about `n_replications` times as long as step 3.
- `block_length="auto"` resolves to a fixed 14 observations, whatever the sampling
  interval, until the interval method is rebuilt. An integer sets it.

## The figure's style

`style` sets the step 4 figure's presentation and nothing else:

```python
result = its2s.estimate_excess(
    fit, data=df, run_label="styled",
    style={"colors": {"observed": "black", "counterfactual": "tab:blue"},
           "fonts": {"title": 14}, "figsize": (10, 4), "dpi": 200})
```

`colors` takes any of `observed`, `counterfactual`, `event`, `training`, `test` and
`post_event`; `fonts` any of `title`, `axis_label`, `tick` and `legend`.
