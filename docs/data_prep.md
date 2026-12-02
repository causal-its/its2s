# Declaring the design

Step 0 is where every choice of the analysis is made: the windows, the folds, the
seasonality, the model families, the criteria, the check origins and the sub-periods.
You build a `Design` piece by piece, look at it with `preview()`, and seal it with
`declare_design`. Once sealed, the design is frozen and written to disk before any
model is fit. Nothing later in the workflow can change it.

## The data

The data is a pandas DataFrame with one row per observation:

- a **date column** on a regular grid: daily, weekly, monthly or quarterly, with no
  gaps and no duplicate dates;
- a numeric **outcome column**;
- optionally, **covariate columns**, present on every row including the post-event
  window.

Missing values are an error at step 0, in the outcome and in any declared covariate,
and so is a missing time point. The package does not drop or interpolate them.
Imputation, if you need it, happens before the data reaches the package, and the
intervals do not reflect it.

`Design` copies the frame, so changing your DataFrame afterwards cannot change what is
declared. Steps 1 to 4 take the data again and check it against a fingerprint sealed
at step 0, a hash of the dates and values, so a series edited after declaration is
caught at the next call.

```python
design = its2s.Design(
    df, date_col="week", outcome_col="deaths",
    event_date="2025-12-29", horizon=3, seed=42,
    output_dir="results/", series_label="heat_2025",
)
```

Every argument after `data` is passed by name. `covariate_cols` defaults to no
covariates. `series_label` names the analysis and is where it is written:
`output_dir/series_label/`. A label that already exists is refused, and the message
suggests a new one with today's date appended. One label is one sealed declaration;
declaring again means a new label.

## The three windows

Every analysis cuts the series at two points into three windows:

```text
|---------- TRAINING ----------|---- TEST ----|-- POST-EVENT (H) --|
 earliest pre-event data        last pre-event  event date onward
 models chosen and tuned here   spent ONCE at   effect estimated here
 revisited freely               step 2          as observed minus forecast
```

- **Training window**: the earliest stretch of pre-event data. Models are chosen and
  tuned here and only here, as often as you like, because looking at it spends
  nothing.
- **Test window**: the last stretch of pre-event data, ending one observation before
  the event. It is untouched during screening and spent exactly once, at step 2, to
  check the chosen model against data it has never seen.
- **Post-event window**: from `event_date` forward, `horizon` observations long. The
  excess is estimated here.

The windows are cut in time order, never by random sampling. A model fit on
observations from after the stretch it forecasts has seen the future: trends and
seasonal shifts it should not yet know about, and, because neighbouring observations
are correlated, near-copies of the values it is being scored on. Its scores look
better than its forecasts will be. This is also why cross-validation here is forward
chaining rather than k-fold (see [Cross-validation designs](#cross-validation-designs)).

After step 2, step 3 refits the chosen model on the training and test windows
together, every pre-event observation, so the forecast starts from the observation
just before the event.

## Splits

A split says where the two cuts fall. Declare it in one of three forms:

| form | arguments | means |
|------|-----------|-------|
| counts | `train_obs`, `test_obs` | numbers of observations |
| dates | `train_end`, `test_end` | the last date in each window, inclusive |
| fractions | `train_frac`, `test_frac` | shares of the **pre-event** observations |

```python
design.add_split("sp1", test_obs=52, primary=True)          # train is the rest
design.add_split("sp2", train_end="2024-06-24", test_end="2025-12-22")
design.add_split("sp3", train_frac=0.75)                    # test is the rest
```

- Giving one side implies the other as the remainder of the pre-event rows. Giving
  both, they must account for every pre-event row from the start of training.
- `train_start` starts the training window later than the first row, for any form.
  The rows before it are not used.
- A fraction is a share of the pre-event observations, not of the whole series, so
  the split does not move as post-event data accumulates. It resolves to whole
  observations, and the report shows the result.
- `primary=True` marks the split whose test window you commit to in advance. Exactly
  one split is primary; with a single split it is primary without saying so. You may
  still choose a candidate from another split at step 2, if screening shows the
  primary split was a poor choice, but then the test-window boundary was chosen after
  training-window evidence was visible, and every record from step 2 on says so
  (`split_chosen_after_evidence`).

Step 0 rejects, all in one report: an empty window, overlapping or non-contiguous
windows, a test window that does not end one observation before the event, a window
beyond the data, a post-event window shorter than H, a test window too short for the
check origins, and two splits that resolve to the same windows.

## Cross-validation designs

Screening scores each model by forward-chaining cross-validation inside the training
window. The training window is cut into **folds**, each later than the last. Each
fold is fit on everything up to its cut and scored on the `fold_eval_obs` observations
right after it:

```text
fold 1   |==== training portion ====|eval|
fold 2   |====== training portion ======|eval|
fold 3   |======== training portion ========|eval|
         |------------ training window -------------|  TEST ...
```

```python
design.add_cv("cv1", n_folds=3, fold_eval_obs=3)
```

Folds are laid out backwards from the end of the training window, so the first fold
is the smallest. Every fold's training portion ends strictly before its evaluation
slice, so no fold has seen the future it is scored on. Random k-fold assignment does
not have that property.

How to choose:

- Set `fold_eval_obs` near H. The folds are where hyperparameters are chosen, and a
  model tuned to forecast eleven steps ahead is not thereby good at three. Criterion
  S5 measures the ratio.
- Use at least three folds if you want the fold-stability criterion S2; it cannot be
  computed below three.
- Each extra fold pushes the first cut earlier by `fold_eval_obs`. The smallest
  fold's training portion must still cover two seasonal cycles (criterion S4), and
  step 0 shows you whether it does before any fit is spent.

Forward chaining gives the earliest data the most weight: it is in every fold's
training portion. The design figure's lower panel counts how many folds used each
date, so you can see it.

## Seasonality

```python
design.set_seasonality(cycles=None)                  # no cycle asserted
design.set_seasonality(cycles=["weekly", "annual"])  # e.g. daily data
design.set_seasonality(cycles=["annual"])            # the default
```

You declare cycles in calendar terms; the package derives the seasonal period m from
the sampling interval (annual on weekly data is 52.18 observations) and records both.
If you never call `set_seasonality`, an annual cycle is assumed and the record says it
was assumed.

The declaration fixes the seasonal structure of **every** fit: each fold in screening,
each check fit and the final fit carry exactly the declared cycles. No fit decides for
itself, from its own length, whether a cycle is estimable, so screening scores the
same model structure step 4 uses.

`cycles=None` declares that you are not willing to assert a cycle. Criterion S1 then
benchmarks against a non-seasonal naive forecast, S4 is not applicable, and no
event-phase check origin is placed.

## Model families

```python
design.add_family("prophet_xgb", n_trials=100)
design.add_family("arima", n_trials=20)
```

Two families are available: `prophet_xgb` (a Prophet trend-and-seasonality model with
an XGBoost model on its residuals) and `arima` (seasonal ARIMA). `neuralprophet` is
withheld in this release; see [Screening and the check](model_selection.md#families).

`n_trials` is the search budget. `n_trials=0` screens the default configuration with no
search; `n_trials=1` is refused as almost certainly a mistake. `fixed` and `bounds`
shape the search; see [the search](model_selection.md#the-search).

## Criteria

```python
design.set_criteria(S1=0.9, S2=True, C2=None)
```

Naming a criterion selects it: a value sets its threshold, `True` selects it at its
default, `None` deselects it. S5 is two-sided and takes a pair, `S5=(0.5, 2.0)`. If you
never call `set_criteria`, S1, S3 and S4 and all three check criteria apply at their
defaults. The criteria themselves are described in
[Screening and the check](model_selection.md#the-screening-criteria).

Repeated calls **accumulate**: a criterion you do not name keeps its current state. A
criterion you name again is **overwritten**, with no trace of the earlier value:

```python
design.set_criteria(S1=0.9)
design.set_criteria(S3=2.5)   # S1 is still 0.9
design.set_criteria(S1=0.8)   # S1 is now 0.8; the record holds only 0.8
```

## Check origins

Step 2 forecasts H steps ahead from several **origins** inside the test window, refitting
at each. Where they fall is declared and sealed here, so they cannot later be moved
toward a stretch where the model does well.

```python
design.set_check(n_origins=4)                                   # the default; 3 to 6
design.set_check(origin_dates=["2025-03-03", "2025-07-07", "2025-10-06"])
```

Under a count, the first origin is the end of the training window, the last is H
before the end of the test window, and one is the **event-phase origin**, the latest
test-window date at the same point in the seasonal cycle as the event. The rest are
spaced evenly between. Origins must be at least H apart, so n origins need a test
window of at least n times H observations. The report gives the **maximum seasonal
gap**, the largest share of the cycle no origin tests; above 0.5 is a warning.

## Sub-periods

```python
design.add_sub_period("acute", "2025-12-29", "2026-01-05")
```

A sub-period names a stretch of the post-event window, inclusive start and end, over
which step 4 reports the excess separately. Sub-periods may overlap. The whole
post-event window is always reported as `full_window`. Declaring them in advance is
what makes reporting several windows legitimate; choosing one after seeing which looks
best would not be.

## Looking before declaring: explore

```python
look = its2s.explore(df, "week", "deaths", before="2024-12-30")
design.set_exploration(look)
```

`explore` plots the series, a periodogram, the autocorrelation at candidate lags and a
seasonal decomposition, to inform the seasonality declaration and the split. It reads
only rows strictly **before** the boundary date. Set the boundary at the start of the
test window: exploring all the pre-event data would let the test window inform the
choice of cycle and family, which silently undoes the point of step 2.
`set_exploration` stamps the boundary and row count into the sealed record, and step 0
warns about any split whose training window ends before the boundary.

## Preview, declare, and the design figure

```python
findings = design.preview()          # prints what would be sealed; writes nothing
declared = its2s.declare_design(design)
```

`preview()` prints exactly the report `declare_design` would write, with every error
and warning, and returns them as a list instead of raising. `declare_design` stops with
one grouped report if there is any error, having written nothing and fit nothing.
Otherwise it seals the design and writes `00_design/`: the record, the report, and the
design figure. The figure has two panels on one date axis: the folds, test window,
origins and post-event window as a timeline, and the count of folds that used each
date for training and evaluation.

In a notebook or an IPython session, `preview()` also shows the figure inline. In a
plain script it prints the text only, because the package never opens a plot window.
A script user sees the figure in one of these ways:

```python
# Before sealing: draw it from the resolved design, then save it.
from its2s.design import resolve
from its2s.outputs.design_plot import design_figure

resolved, findings = resolve(design)
design_figure(resolved).savefig("design_preview.png", dpi=150, bbox_inches="tight")

# After sealing: redraw it from the record ...
declared.figure().savefig("design.png", dpi=150, bbox_inches="tight")
# ... or open the copy declare_design wrote:
# results/heat_2025/00_design/00-design_plot.png
```

`resolve` and `design_figure` live in submodules rather than the top-level package;
they are the functions `preview()` itself calls.
